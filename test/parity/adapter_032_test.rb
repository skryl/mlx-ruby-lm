# frozen_string_literal: true

require_relative "../test_helper"
require "tmpdir"

class Adapter032Test < Minitest::Test
  include ParityTestHelpers

  MX = MLX::Core
  Tuner = MlxLm::Tuner
  Loader = MlxLm::LoadUtils
  Switch = MlxLm::Models::SwitchLayers
  CONFIG = {
    "model_type" => "llama", "hidden_size" => 64, "num_hidden_layers" => 2, "vocab_size" => 128,
    "num_attention_heads" => 2, "num_key_value_heads" => 2, "intermediate_size" => 96,
    "rms_norm_eps" => 1e-6, "tie_word_embeddings" => true
  }.freeze

  def test_adapter_and_sharded_load
    Dir.mktmpdir do |dir|
      klass, args = MlxLm::Models.get_classes(CONFIG)
      model = klass.new(args.from_dict(CONFIG)).eval
      tokenizer = Loader.load_tokenizer(File.join(fixtures_dir, "gpt2_tokenizer"))
      Loader.save(dir, model, tokenizer, CONFIG)
      ids = MX.array([[1, 4, 3]])
      expected = model.call(ids).to_a
      sharded, _, loaded = Loader.sharded_load(dir, return_config: true)
      assert_equal CONFIG, loaded
      assert_arrays_close expected, sharded.call(ids).to_a

      %w[lora dora].each do |mode|
        source, = Loader.load_model(dir)
        params = {"rank" => 4, "scale" => 1.5, "keys" => ["model.embed_tokens", "self_attn.q_proj"]}
        Tuner.apply_lora_layers(source, num_layers: 1, config: params, use_dora: mode == "dora")
        assert_instance_of MLX::NN::Linear, source.layers.first.self_attn.q_proj
        assert_instance_of MLX::NN::Linear, source.layers.last.self_attn.v_proj
        assert_equal [64, 4], source.layers.last.self_attn.q_proj.lora_a.shape
        assert_equal [128, 4], source.model.embed_tokens.lora_a.shape
        source.layers.last.self_attn.q_proj.lora_b = MX.ones([4, 64]) * 0.15
        source.model.embed_tokens.lora_b = MX.ones([4, 64]) * 0.3
        expected_output = source.call(ids).to_a
        refute_equal expected, expected_output

        adapter = File.join(dir, mode)
        FileUtils.mkdir_p(adapter)
        config = {"fine_tune_type" => mode, "num_layers" => 1, "lora_parameters" => params}
        File.write(File.join(adapter, "adapter_config.json"), JSON.generate(config))
        weights = MLX::Utils.tree_flatten(source.parameters).to_h.select { |key, _| key.end_with?(".lora_a", ".lora_b", ".m") }
        assert_equal mode == "dora" ? 6 : 4, weights.length
        MX.save_safetensors(File.join(adapter, "adapters.safetensors"), weights)
        actual, = Loader.load(dir, adapter_path: adapter)
        assert_arrays_close expected_output, actual.call(ids).to_a
        Tuner.fuse_adapters(actual)
        assert_instance_of MLX::NN::Embedding, actual.model.embed_tokens
        assert_arrays_close expected_output, actual.call(ids).to_a, atol: 1e-4
      end
    end
  end

  def test_adapter_overlay_rejects_wrong_shapes_and_non_adapter_tensors
    klass, args = MlxLm::Models.get_classes(CONFIG)
    source = klass.new(args.from_dict(CONFIG))
    base = source.layers.last.self_attn.q_proj
    params = {"rank" => 4, "scale" => 1.5, "keys" => ["self_attn.q_proj"]}
    Tuner.linear_to_lora_layers(source, 1, params)
    assert_instance_of Tuner::LoRALinear, source.layers.last.self_attn.q_proj
    Tuner.remove_lora_layers(source)
    assert_same base, source.layers.last.self_attn.q_proj
    Dir.mktmpdir do |dir|
      File.write(File.join(dir, "adapter_config.json"), JSON.generate("num_layers" => 1, "lora_parameters" => params))
      weights = {
        "model.layers.1.self_attn.q_proj.linear.weight" => MX.zeros([64, 64]),
        "model.layers.1.self_attn.q_proj.lora_a" => MX.zeros([64, 8])
      }
      MX.save_safetensors(File.join(dir, "adapters.safetensors"), weights)
      error = assert_raises(ArgumentError) { Tuner.load_adapters(source, dir) }
      assert_includes error.message, "is not an adapter parameter"
      assert_includes error.message, "expected [64, 4]"
      assert_same base, source.layers.last.self_attn.q_proj.linear
    end
  end

  def test_expert_updates_are_routed_and_match_python
    expected = python_eval(<<~PY)
      import json
      import mlx.core as mx
      from mlx_lm.tuner.lora import LoRASwitchLinear
      layer = LoRASwitchLinear(8, 4, 2, r=2, scale=0.5, bias=True)
      layer.linear.weight = mx.ones((2,4,8)) / 4
      layer.linear.bias = mx.arange(8, dtype=mx.float32).reshape(2,4)
      layer.lora_a = mx.arange(32, dtype=mx.float32).reshape(2,2,8) / 32
      layer.lora_b = mx.arange(16, dtype=mx.float32).reshape(2,4,2) / 16
      x, ids = mx.ones((2,1,8)), mx.array([0,1])
      print(json.dumps(layer(x, ids, sorted_indices=True).tolist()))
    PY
    adapter = Tuner::LoRASwitchLinear.new(8, 4, 2, r: 2, scale: 0.5, bias: true)
    adapter.linear.weight = MX.ones([2, 4, 8]) / 4
    adapter.linear.bias = MX.arange(8, dtype: MX.float32).reshape(2, 4)
    adapter.lora_a = MX.arange(32, dtype: MX.float32).reshape(2, 2, 8) / 32
    adapter.lora_b = MX.arange(16, dtype: MX.float32).reshape(2, 4, 2) / 16
    x, ids = MX.ones([2, 1, 8]), MX.array([0, 1])
    assert_arrays_close expected, adapter.call(x, ids, sorted_indices: true).to_a
    assert_arrays_close expected, adapter.fuse.call(x, ids).to_a
  end

  def test_quantized_dense_tied_embedding_and_expert_fusion
    input = MX.ones([2, 1, 64])
    ids = MX.array([0, 1])
    layers = [
      [MLX::NN::Linear.new(64, 32, bias: true), Tuner::LoRALinear, [input]],
      [MLX::NN::Linear.new(64, 32, bias: false), Tuner::DoRALinear, [input]],
      [MLX::NN::Embedding.new(32, 64), Tuner::LoRAEmbedding, [ids]],
      [MLX::NN::Embedding.new(32, 64), Tuner::DoRAEmbedding, [ids]],
      [Switch::SwitchLinear.new(64, 32, 2, bias: true), Tuner::LoRASwitchLinear, [input, ids]]
    ]
    layers.each do |base, adapter_class, args|
      quantized = base.to_quantized(bits: 8, group_size: 32)
      adapted = adapter_class.from_base(quantized, r: 4, scale: 2.0)
      adapted.lora_b = MX.ones(adapted.lora_b.shape) / 8
      dense = adapted.fuse(dequantize: true)
      assert_instance_of base.class, dense
      assert_arrays_close adapted.call(*args).to_a, dense.call(*args).to_a, atol: 1e-4
      if base.respond_to?(:as_linear)
        assert_arrays_close adapted.as_linear(input).to_a, dense.as_linear(input).to_a, atol: 1e-4
      end
      packed = adapted.fuse
      assert_instance_of quantized.class, packed
      assert_equal [8, 32], [packed.bits, packed.group_size]
    end
  end
end
