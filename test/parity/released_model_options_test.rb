# frozen_string_literal: true

require_relative "../model_parity_helpers"

class ReleasedModelOptionsTest < Minitest::Test
  include ModelParityHelpers

  TOKENS = [[1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]].freeze
  CONFIGS = %w[legacy_architectures routing_updates].map do |file|
    JSON.parse(File.read(File.expand_path("../fixtures/#{file}.json", __dir__)))
  end.reduce(&:merge).freeze

  def test_phi3_partial_rotary_with_long_context_scaling
    config = CONFIGS.fetch("phi3").merge(
      "partial_rotary_factor" => 0.5, "original_max_position_embeddings" => 4,
      "rope_scaling" => {"type" => "longrope", "short_factor" => [1.0] * 8, "long_factor" => [1.8] * 8}
    )
    assert_reference_models(["phi3"], configs: {"phi3" => config})
    args = MlxLm::Models::Phi3::ModelArgs.from_dict(config)
    assert_instance_of MlxLm::Models::SuScaledRoPE, MlxLm::Models::Phi3::Attention.new(args).rope
  end

  def test_phi3_linear_scaling_and_loop_projection_width
    configs = {
      "phi3" => CONFIGS.fetch("phi3").merge(
        "partial_rotary_factor" => 0.5,
        "rope_scaling" => {"type" => "linear", "factor" => 2.5, "long_factor" => 1.0}
      ),
      "iquestloopcoder" => CONFIGS.fetch("iquestloopcoder").merge("head_dim" => 4),
    }
    assert_reference_models(configs.keys, configs: configs)
  end

  def test_model_sharding_preserves_single_rank_outputs
    mx = MLX::Core
    %w[exaone_moe iquestloopcoder].each do |name|
      model = build_model(name)
      tokens = mx.array(TOKENS)
      baseline = model.call(tokens)
      model.shard
      actual = model.call(tokens)
      assert_arrays_close baseline.to_a, actual.to_a, atol: 1e-5, msg: name
    end
  end

  def test_two_rank_weight_slices_include_loop_gates_and_shared_experts
    mx = MLX::Core
    # Check the exact rank-one slices without invoking distributed collectives.
    partition = Struct.new(:size, :rank).new(2, 1)
    loop_model = build_model("iquestloopcoder")
    gate = loop_model.model.gate_projections.first
    gate.weight = mx.arange(32, dtype: mx.float32).reshape(4, 8)
    gate.bias = mx.arange(4, dtype: mx.float32)
    loop_model.shard(partition)
    assert_equal [2.0, 3.0], gate.bias.to_a
    assert_equal (16...32).to_a, gate.weight.to_a.flatten
    assert_equal [16, 32], loop_model.layers.first.self_attn.q_proj.weight.shape
    assert_equal [32, 16], loop_model.layers.first.self_attn.o_proj.weight.shape

    exaone = build_model("exaone_moe")
    exaone.shard(partition)
    moe, dense = exaone.layers.map(&:mlp)
    assert_equal [4, 16, 32], moe.switch_mlp.gate_proj.weight.shape
    assert_equal [32, 16], moe.shared_experts.down_proj.weight.shape
    assert_equal [32, 32], dense.gate_proj.weight.shape
    assert_equal 1, exaone.layers.first.self_attn.n_kv_heads
  end

  private

  def build_model(name)
    config = CONFIGS.fetch(name)
    klass, args = MlxLm::Models.get_classes(config)
    model = klass.new(args.from_dict(config))
    model.eval
    model
  end
end
