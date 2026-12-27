# frozen_string_literal: true

require_relative "../test_helper"
require "tmpdir"

class PrismHadamardTest < Minitest::Test
  include ParityTestHelpers

  MODEL = MlxLm::Models::PrismHadamardQwen35
  MX = MLX::Core
  CONFIG = JSON.parse(File.read(File.expand_path("../fixtures/transformers_032.json", __dir__)))
    .fetch("prism_hadamard_qwen35")

  def test_signed_rotation_round_trip_and_invalid_packs
    x = MX.arange(1024).astype(MX.float32).reshape(1, 1024)
    signs = MX.where(MX.greater(x, 600), 1.0, -1.0).reshape(-1)
    rotated = MODEL.hadamard_rotate(x, 512, signs)
    reconstructed = MODEL.hadamard_rotate(rotated, 512, signs, inverse: true)
    assert_operator MX.max(MX.abs(x - reconstructed)).item, :<, 0.001
    assert_raises(ArgumentError) { MODEL::HadamardQuantizedLinear.new(512, 64, 384) }
    assert_raises(ArgumentError) { MODEL::HadamardQuantizedLinear.new(768, 64, 512) }
    assert_raises(ArgumentError) { MODEL::ModelArgs.from_dict(CONFIG.merge("schema_version" => 1)) }
    assert_raises(ArgumentError) { MODEL::ModelArgs.from_dict(CONFIG.merge("modules" => [])) }
    assert_raises(ArgumentError) { MODEL::ModelArgs.from_dict(CONFIG.merge("gdn_activation_layout" => "flat")) }
    assert_raises(ArgumentError) { MODEL::ModelArgs.from_dict(CONFIG.merge("quantization" => {"bits" => 8})) }
    model = MODEL::Model.new(MODEL::ModelArgs.from_dict(CONFIG))
    assert_raises(ArgumentError) { model.sanitize({}) }
    weights = MLX::Utils.tree_flatten(model.parameters).to_h
    weights["language_model.model.embed_tokens.signs"] = MX.zeros([512])
    assert_raises(ArgumentError) { model.sanitize(weights) }
  end

  def test_text_and_vision_namespace_checkpoints_match_python
    Dir.mktmpdir do |dir|
      # On Apple silicon Python defaults to Metal even during the Ruby CPU suite.
      # Compare the float16 quantized operations on the same device.
      device = MX.default_device == MX.gpu ? "gpu" : "cpu"
      logits = python_eval(<<~PY)
        import json, os
        import mlx.core as mx
        from mlx_lm.models import prism_hadamard_qwen35 as prism
        from mlx.utils import tree_flatten

        mx.set_default_device(mx.#{device})
        config = json.loads(#{CONFIG.to_json.to_json})
        mx.random.seed(9)
        model = prism.Model(prism.ModelArgs.from_dict(config))
        weights = dict(tree_flatten(model.parameters()))
        for record in config["modules"]:
            prefix = "language_model." + record["path"] + "."
            rows, width = weights[prefix + "weight"].shape
            values = mx.random.uniform(-0.05, 0.05, shape=(rows, width * 16)).astype(mx.float16)
            for key, tensor in zip(("weight", "scales", "biases"), mx.quantize(values, 128, 2)):
                weights[prefix + key] = tensor
            weights[prefix + "signs"] = mx.where(mx.arange(width * 16) % 3 == 0, 1.0, -1.0)
        model.load_weights(list(weights.items()))
        model.eval()
        model.save_weights(os.path.join(#{dir.to_json}, "model.safetensors"))
        tokens = mx.array([[1, 2, 3]])
        cache = model.make_cache()
        print(json.dumps([model(tokens).tolist(), model(tokens[:, :-1], cache=cache).tolist(),
                          model(tokens[:, -1:], cache=cache).tolist()]))
      PY

      weights = MX.load(File.join(dir, "model.safetensors"))
      MODEL::NAMESPACES.each do |schema, namespace|
        config = CONFIG.merge("schema_version" => schema, "tensor_namespace" => namespace)
        model = MODEL::Model.new(MODEL::ModelArgs.from_dict(config))
        packed = if schema == 1
          weights.transform_keys { |name| name.delete_prefix("language_model.") }
        else
          weights.merge("vision_tower.proj.weight" => MX.ones([1]))
        end
        model.load_weights(model.sanitize(packed).to_a, strict: true)
        model.eval
        tokens = MX.array([[1, 2, 3]])
        cache = model.make_cache
        full = model.call(tokens)
        prefix = model.call(tokens[:all, 0...-1], cache: cache)
        path = File.join(dir, "prompt.safetensors")
        MlxLm::Cache.save_prompt_cache(path, cache)
        decode = model.call(tokens[:all, -1..], cache: MlxLm::Cache.load_prompt_cache(path))
        [full, prefix, decode].zip(logits).each do |out, expected|
          assert_arrays_close(expected, out.to_a, atol: 1e-3)
        end
      end
    end
  end
end
