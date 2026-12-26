# frozen_string_literal: true

require_relative "../model_parity_helpers"

class DecoderUpdatesTest < Minitest::Test
  include ModelParityHelpers

  CONFIGS = JSON.parse(File.read(File.expand_path("../fixtures/decoder_updates.json", __dir__)))
  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze

  def test_upstream_weights_and_logits
    assert_reference_models(CONFIGS.keys)
  end

  def test_alternate_rope_and_dense_mamba_modes
    configs = {
      "phimoe" => CONFIGS.fetch("phimoe").merge(
        "rope_scaling" => {
          "short_factor" => [1.0, 1.0], "long_factor" => [1.25, 1.5],
          "short_mscale" => 1.0, "long_mscale" => 1.15,
        }
      ),
      "internlm2" => CONFIGS.fetch("internlm2").merge(
        "rope_scaling" => {"type" => "linear", "factor" => 2.0}, "bias" => false, "tie_word_embeddings" => true
      ),
      "granitemoehybrid" => CONFIGS.fetch("granitemoehybrid").merge(
        "num_local_experts" => nil, "position_embedding_type" => "nope", "tie_word_embeddings" => false,
        "mlp_bias" => true, "layer_types" => %w[attention mamba]
      ),
    }
    assert_reference_models(configs.keys, configs: configs)
  end

  def test_qwen3_moe_handles_dense_prefix_and_pipeline_partition
    mx = MLX::Core
    model = build_model("qwen3_moe")
    assert_instance_of MlxLm::Models::Qwen3Moe::MLP, model.layers.first.mlp
    model.model.pipeline(Struct.new(:size, :rank).new(2, 0))
    assert_equal 1, model.layers.length
    assert_instance_of MlxLm::Models::Qwen3Moe::Qwen3MoeSparseMoeBlock, model.layers.first.mlp
    prefix = "model.layers.1.mlp"
    weights = {}
    %w[up_proj gate_proj down_proj].each do |projection|
      4.times { |i| weights["#{prefix}.experts.#{i}.#{projection}.weight"] = mx.ones([4, 4]) * i }
    end
    result = model.sanitize(weights)
    assert_equal 3, result.size
    assert_equal [0.0, 1.0, 2.0, 3.0], result.fetch("#{prefix}.switch_mlp.up_proj.weight")[:all, 0, 0].to_a
  end

  def test_qwen3_vl_new_checkpoint_namespaces
    mx = MLX::Core
    weights = {
      "visual.proj.weight" => mx.zeros([8, 8]),
      "model.visual.proj.weight" => mx.zeros([8, 8]),
      "model.language_model.embed_tokens.weight" => mx.ones([32, 16]),
      "lm_head.weight" => mx.ones([32, 16]),
    }
    expected = %w[language_model.model.embed_tokens.weight language_model.lm_head.weight]
    assert_equal expected, build_model("qwen3_vl").sanitize(weights).keys

    model = build_model("qwen3_vl_moe")
    weights["model.language_model.layers.1.mlp.experts.gate_up_proj"] = mx.arange(48).reshape(2, 4, 6)
    weights["model.language_model.layers.1.mlp.experts.down_proj"] = mx.ones([2, 3, 4])
    result = model.sanitize(weights)
    prefix = "language_model.model.layers.1.mlp"
    assert_equal 5, result.size
    assert_equal expected, result.keys.take(2)
    gate = result.fetch("#{prefix}.switch_mlp.gate_proj.weight")
    assert_equal [2, 3, 4], gate.shape
    assert_equal [0, 6, 12, 18], gate[0, 0].to_a
    assert_equal({group_size: 64, bits: 8}, model.quant_predicate.call("#{prefix}.gate", nil))
  end

  def test_sparsemixer_normalizes_each_jitter_band_independently
    mx = MLX::Core
    gates = mx.array([[1.0, 1.0, 0.2], [1.0, -0.4, -0.6]])
    indices, scores = MlxLm::Models::PhiMoe.sparsemixer(gates, top_k: 2, jitter_eps: 0.01)
    assert_equal [[0, 1], [0, 1]], indices.to_a
    assert_arrays_close([[0.5, 1.0], [1.0, 1.0]], scores.to_a)
    assert_raises(ArgumentError) { build_model("phimoe", "num_experts_per_tok" => 5) }
    assert_raises(ArgumentError) { build_model("internlm2", "rope_scaling" => {"type" => "linear"}) }
  end

  def test_tensor_parallel_projections_and_sinks
    mx = MLX::Core
    tokens = mx.array(TOKENS, dtype: mx.int32)
    %w[qwen3_moe gpt_oss].each do |name|
      model = build_model(name)
      expected = model.call(tokens)
      model.shard
      assert_operator (model.call(tokens) - expected).abs.max.item, :<, 1e-5
    end

    model = build_model("gpt_oss")
    layer = model.layers.first
    layer.self_attn.sinks = mx.arange(0, 4, 1, mx.float32)
    layer.mlp.experts.down_proj.bias = mx.ones([4, 16])
    model.shard(Struct.new(:size, :rank).new(2, 1))
    assert_equal [2, 3], layer.self_attn.sinks.to_a
    assert_equal [4, 16, 16], layer.mlp.experts.down_proj.weight.shape
    assert_equal 0.5, layer.mlp.experts.down_proj.bias[0, 0].item
    assert_equal({group_size: 64, bits: 8}, model.quant_predicate.call("model.layers.0.mlp.router", nil))
  end

  def test_granite_dense_checkpoint_and_rope_parameters
    mx = MLX::Core
    model = build_model("granitemoehybrid", "num_local_experts" => nil)
    assert_equal 70_000, model.args.rope_theta
    assert_instance_of MlxLm::Models::GraniteMoeHybrid::GraniteMoeHybridMLP, model.layers.first.mlp
    converted = model.sanitize(
      "model.layers.0.shared_mlp.input_linear.weight" => mx.ones([48, 16]),
      "model.layers.0.shared_mlp.output_linear.weight" => mx.ones([16, 24]),
      "lm_head.weight" => mx.ones([32, 16])
    )
    assert_equal 3, converted.size
    assert_equal [24, 16], converted.fetch("model.layers.0.mlp.gate_proj.weight").shape
    assert_equal [16, 24], converted.fetch("model.layers.0.mlp.down_proj.weight").shape
    assert_raises(ArgumentError) { build_model("granitemoehybrid", "layer_types" => %w[mamba unknown]) }
  end

  private

  def build_model(name, overrides = {})
    config = CONFIGS.fetch(name).merge(overrides)
    model_class, args_class = MlxLm::Models.get_classes(config)
    model_class.new(args_class.from_dict(config))
  end
end
