# frozen_string_literal: true

require_relative "../test_helper"
require "tmpdir"

class Checkpoint032Test < Minitest::Test
  include ParityTestHelpers

  MX = MLX::Core
  Loader = MlxLm::LoadUtils
  Quant = MlxLm::Quantize
  CONFIG = {
    "model_type" => "llama", "hidden_size" => 64, "num_hidden_layers" => 1, "vocab_size" => 128,
    "num_attention_heads" => 2, "num_key_value_heads" => 2, "intermediate_size" => 96,
    "rms_norm_eps" => 1e-6, "tie_word_embeddings" => true
  }.freeze

  def model
    klass, args = MlxLm::Models.get_classes(CONFIG)
    klass.new(args.from_dict(CONFIG)).eval
  end

  def test_native_file_dtypes_and_metadata
    Dir.mktmpdir do |dir|
      path = File.join(dir, "model.safetensors")
      tensors = %i[int8 uint8 int16 uint16 int32 uint32 int64 uint64 bfloat16 float16 float32].to_h do |name|
        [name.to_s, MX.arange(8).astype(MX.public_send(name))]
      end
      MX.save_safetensors(path, tensors, metadata: {"description" => "native"})
      actual, metadata = MlxLm::WeightUtils.load_safetensors(path, return_metadata: true)
      assert_equal "native", metadata.fetch("description")
      tensors.each do |key, tensor|
        assert_equal tensor.dtype, actual.fetch(key).dtype
        assert_equal tensor.to_a, actual.fetch(key).to_a
      end
    end
  end

  def test_mixed_format_shards_and_quantization_inference
    source = model
    before = Loader.get_total_parameters(source)
    assert_in_delta 32, Loader.compute_bits_per_weight(source), 1e-5
    _, config = Loader.quantize_model(source, CONFIG, group_size: 32, bits: 4, quant_predicate: lambda do |path, _|
      path.end_with?("q_proj") ? {group_size: 64, bits: 8} : true
    end)
    key = "model.layers.0.self_attn.q_proj"
    assert_nil CONFIG["quantization"]
    assert_equal 8, config.dig("quantization", key, "bits")
    assert_equal before, Loader.get_total_parameters(source)
    assert_operator Loader.compute_bits_per_weight(source), :<, 10
    ids = MX.array([[1, 3, 5]])
    expected = source.call(ids).to_a

    # Deliberately remove the per-layer entry so the loader must infer it
    # from the stored weight and scale tensors.
    config.fetch("quantization").delete(key)
    Dir.mktmpdir do |dir|
      index = Loader.save(dir, source, nil, config, max_file_size_gb: 0.00001)
      assert_operator index.fetch("weight_map").values.uniq.size, :>, 1
      assert_equal before, index.dig("metadata", "total_parameters")
      actual, = Loader.load_model(dir, lazy: true)
      assert_equal 8, actual.layers.first.self_attn.q_proj.bits
      assert_arrays_close(expected, actual.call(ids).to_a)
      Loader.dequantize_model(actual)
      assert_instance_of MLX::NN::Linear, actual.layers.first.self_attn.q_proj
      assert_instance_of MLX::NN::Embedding, actual.model.embed_tokens
      assert_arrays_close(expected, actual.call(ids).to_a, atol: 1e-3)
    end
  end

  def test_packed_scale_inference_and_format_validation
    layer = MLX::NN::Linear.new(64, 32, bias: false)
    %w[mxfp4 mxfp8 nvfp4].each do |mode|
      spec = Quant.params(mode: mode)
      weights = {"x.scales" => MX.zeros([32, 64 / spec["group_size"]], MX.uint8),
                 "x.weight" => MX.zeros([32, 2 * spec["bits"]], MX.uint32)}
      assert_equal spec, Loader.infer_quant_config("x", layer, weights)
    end
    assert_raises(ArgumentError) { Quant.compressed_tensors_quantization("format" => "float-quantized") }
    assert_equal "mxfp4", Quant.compressed_tensors_quantization("format" => "mxfp4-pack-quantized")["mode"]
  end

  def test_awq_repacking_matches_python
    expected = python_eval(<<~PY)
      import json
      import mlx.core as mx
      from mlx_lm.utils import _transform_awq_weights
      weights = {"x.qweight": mx.arange(32, dtype=mx.int32).reshape(16,2) * 10000001,
                 "x.qzeros": mx.array([[4, 23],[2, 32]]), "x.scales": mx.ones((2,16))}
      out, _ = _transform_awq_weights(weights, {"group_size": 8})
      print(json.dumps({k:v.tolist() for k,v in out.items()}))
    PY
    weights = {"x.qweight" => MX.arange(32).reshape(16, 2) * 10_000_001,
               "x.qzeros" => MX.array([[4, 23], [2, 32]]), "x.scales" => MX.ones([2, 16])}
    actual, = Quant.transform_awq_weights(weights, "group_size" => 8)
    assert_equal expected, actual.transform_values(&:to_a)
    assert_raises(ArgumentError) { Quant.transform_awq_weights(weights.merge("x.g_idx" => nil), {}) }
  end

  def test_config_tag_roundtrip_strict_loading_and_chunk_boundaries
    Dir.mktmpdir do |dir|
      path = File.join(dir, "config.json")
      settings = CONFIG.merge("time_step_limit" => [0.0, Float::INFINITY, -Float::INFINITY, Float::NAN],
                              "vision_config" => {}, "_name_or_path" => "old")
      Loader.save_config(settings, path)
      raw = JSON.parse(File.read(path))
      assert_equal({"__float__" => "Infinity"}, raw.fetch("time_step_limit")[1])
      refute raw.key?("vision_config")
      refute raw.key?("_name_or_path")
      assert settings.key?("vision_config")
      loaded = Loader.load_config(dir)
      assert loaded["time_step_limit"].last.nan?
      assert_equal(-Float::INFINITY, loaded["time_step_limit"][2])
      assert_raises(Errno::ENOENT) { Loader.load_model(dir) }
      model, config = Loader.load_model(dir, strict: false, model_config: {num_hidden_layers: 2})
      assert_equal 2, model.layers.length
      assert_equal 2, config["num_hidden_layers"]
      MX.save_safetensors(File.join(dir, "model.safetensors"), {"bad_key" => MX.ones([2])})
      assert_raises(ArgumentError) { Loader.load_model(dir) }
      File.write(File.join(dir, "model.safetensors.index.json"), JSON.generate("weight_map" => {"x" => "../bad"}))
      assert_raises(ArgumentError) { Loader.load_model(dir) }
    end
    shards = Loader.make_shards({"large" => MX.ones([512]), "small" => MX.ones([3])}, max_file_size_gb: 1.0 / (1 << 20))
    assert_equal [%w[large], %w[small]], shards.map(&:keys)
    assert_equal 2, Loader.common_prefix_len([1, 2, 3], [1, 2, 7])
  end
end
