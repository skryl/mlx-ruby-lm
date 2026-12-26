$LOAD_PATH.unshift File.expand_path("../../lib", __dir__)
$LOAD_PATH.unshift File.expand_path("../../mlx-ruby/lib", __dir__)

require "mlx"
require "minitest/autorun"

require_relative "../../lib/mlx_lm/model_args"
require_relative "../../lib/mlx_lm/models"
require_relative "../../lib/mlx_lm/models/cache"
require_relative "../../lib/mlx_lm/models/recurrent_gemma"
require_relative "../../lib/mlx_lm/models/falcon_h1"
require_relative "../../lib/mlx_lm/models/granitemoehybrid"
require_relative "../../lib/mlx_lm/models/jamba"

class GranitemoehybridJambaModelsTest < Minitest::Test
  def setup
    @mx = MLX::Core
  end

  def test_granitemoehybrid_construct_forward_shape_sanitize_mapping_and_cache
    args = MlxLm::Models::GraniteMoeHybrid::ModelArgs.from_dict({
      "model_type" => "granitemoehybrid",
      "vocab_size" => 73,
      "hidden_size" => 32,
      "intermediate_size" => 64,
      "num_hidden_layers" => 2,
      "max_position_embeddings" => 128,
      "num_attention_heads" => 4,
      "num_key_value_heads" => 2,
      "attention_bias" => false,
      "embedding_multiplier" => 1.0,
      "attention_multiplier" => 1.0,
      "logits_scaling" => 1.0,
      "residual_multiplier" => 1.0,
      "num_local_experts" => 2,
      "num_experts_per_tok" => 1,
      "shared_intermediate_size" => 32,
      "mamba_n_heads" => 4,
      "mamba_d_head" => 8,
      "mamba_d_conv" => 3,
      "layer_types" => ["mamba", "attention"],
      "rms_norm_eps" => 1e-5,
      "rope_theta" => 10_000.0,
      "tie_word_embeddings" => true,
    })
    assert_instance_of MlxLm::Models::GraniteMoeHybrid::ModelArgs, args

    model = MlxLm::Models::GraniteMoeHybrid::Model.new(args)
    @mx.eval(*MLX::Utils.tree_flatten(model.parameters).map { |_, value| value })

    tokens = @mx.array([[1, 2, 3]], dtype: @mx.int32)
    output = model.call(tokens)
    @mx.eval(output)
    assert_equal [1, 3, 73], output.shape

    input_linear = @mx.arange(0, 2 * 128 * 32, 1, @mx.float32).reshape(2, 128, 32)
    output_linear = @mx.zeros([2, 32, 64])
    prefix = "model.layers.0.block_sparse_moe"
    weights = {
      "#{prefix}.input_linear.weight" => input_linear,
      "#{prefix}.output_linear.weight" => output_linear,
      "model.layers.0.mamba.in_proj.weight" => @mx.zeros([324, 32]),
      "model.layers.0.mamba.conv1d.weight" => @mx.ones([288, 1, 3]),
      "model.norm.weight" => @mx.ones([32]),
      "lm_head.weight" => @mx.zeros([73, 32]),
    }

    sanitized = model.sanitize(weights)
    gate = sanitized.fetch("#{prefix}.switch_mlp.gate_proj.weight")
    up = sanitized.fetch("#{prefix}.switch_mlp.up_proj.weight")
    refute sanitized.key?("#{prefix}.input_linear.weight")
    refute sanitized.key?("#{prefix}.output_linear.weight")
    refute sanitized.key?("lm_head.weight")
    assert_equal [2, 64, 32], gate.shape
    assert_equal input_linear.to_a, @mx.concatenate([gate, up], 1).to_a
    assert_same output_linear, sanitized.fetch("#{prefix}.switch_mlp.down_proj.weight")
    assert_equal [288, 3, 1], sanitized.fetch("model.layers.0.mamba.conv1d.weight").shape
    assert sanitized.key?("model.layers.0.mamba.in_proj.weight")
    assert sanitized.key?("model.norm.weight")
    assert_equal({ group_size: 64, bits: 8 }, model.quant_predicate.call("#{prefix}.router.layer", nil))

    cache = model.make_cache
    assert_equal [MlxLm::ArraysCache, MlxLm::KVCache], cache.map(&:class)
    model.call(tokens, cache: cache)
    assert_equal [1, 2, 288], cache.first[0].shape
    assert_equal [1, 4, 8, 128], cache.first[1].shape
    assert_equal 3, cache.last.offset
  end
end

class GranitemoehybridJambaModelsJambaConstructForwardShapeSanitizeMappingAndCacheTest < Minitest::Test
  def setup
    @mx = MLX::Core
  end

  def test_jamba_construct_forward_shape_sanitize_mapping_and_cache
    args = MlxLm::Models::Jamba::ModelArgs.from_dict({
      "model_type" => "jamba",
      "hidden_size" => 32,
      "intermediate_size" => 64,
      "num_hidden_layers" => 2,
      "num_attention_heads" => 4,
      "num_key_value_heads" => 2,
      "attn_layer_offset" => 1,
      "attn_layer_period" => 2,
      "expert_layer_offset" => 1,
      "expert_layer_period" => 2,
      "mamba_d_conv" => 3,
      "mamba_d_state" => 16,
      "mamba_expand" => 2,
      "num_experts" => 2,
      "num_experts_per_tok" => 1,
      "rms_norm_eps" => 1e-5,
      "max_position_embeddings" => 128,
      "rope_theta" => 10_000.0,
      "vocab_size" => 79,
      "tie_word_embeddings" => true,
    })
    assert_instance_of MlxLm::Models::Jamba::ModelArgs, args

    model = MlxLm::Models::Jamba::Model.new(args)
    @mx.eval(*MLX::Utils.tree_flatten(model.parameters).map { |_, value| value })

    tokens = @mx.array([[1, 2, 3]], dtype: @mx.int32)
    output = model.call(tokens)
    @mx.eval(output)
    assert_equal [1, 3, 79], output.shape

    expert0 = @mx.array([[1.0, 2.0], [3.0, 4.0]], dtype: @mx.float32)
    expert1 = @mx.array([[5.0, 6.0], [7.0, 8.0]], dtype: @mx.float32)
    weights = {
      "model.layers.0.feed_forward.experts.0.up_proj.weight" => expert0,
      "model.layers.0.feed_forward.experts.1.up_proj.weight" => expert1,
      "model.layers.0.mamba.in_proj.weight" => @mx.zeros([32, 32]).astype(@mx.float32),
      "model.layers.0.temporal_block.linear_out.weight" => @mx.ones([32, 32]).astype(@mx.float32),
      "model.final_layernorm.weight" => @mx.ones([32]).astype(@mx.float32),
    }

    sanitized = model.sanitize(weights)
    stacked_experts = sanitized["model.layers.0.mlp_block.switch_mlp.up_proj.weight"]
    mapped_in_proj = sanitized["model.layers.0.temporal_block.linear_x.weight"]
    pass_through = sanitized["model.layers.0.temporal_block.linear_out.weight"]
    mapped_final_norm = sanitized["model.final_norm.weight"]
    @mx.eval(stacked_experts, mapped_in_proj, pass_through, mapped_final_norm)

    refute sanitized.key?("model.layers.0.feed_forward.experts.0.up_proj.weight")
    refute sanitized.key?("model.layers.0.feed_forward.experts.1.up_proj.weight")
    refute sanitized.key?("model.layers.0.mamba.in_proj.weight")
    refute sanitized.key?("model.final_layernorm.weight")
    assert sanitized.key?("model.layers.0.mlp_block.switch_mlp.up_proj.weight")
    assert sanitized.key?("model.layers.0.temporal_block.linear_x.weight")
    assert sanitized.key?("model.layers.0.temporal_block.linear_out.weight")
    assert sanitized.key?("model.final_norm.weight")
    assert_equal [2, 2, 2], stacked_experts.shape
    assert_equal expert0.to_a, stacked_experts[0].to_a
    assert_equal expert1.to_a, stacked_experts[1].to_a

    cache = model.make_cache
    assert_equal 2, cache.length
  end
end

class GranitemoehybridJambaModelsModelsRegisteredAndResolveTest < Minitest::Test
  def test_models_registered_and_resolve
    assert MlxLm::Models::REGISTRY.key?("granitemoehybrid"), "granitemoehybrid should be registered"
    assert MlxLm::Models::REGISTRY.key?("jamba"), "jamba should be registered"

    model_class, args_class = MlxLm::Models.get_classes({ "model_type" => "granitemoehybrid" })
    assert_equal MlxLm::Models::GraniteMoeHybrid::Model, model_class
    assert_equal MlxLm::Models::GraniteMoeHybrid::ModelArgs, args_class

    model_class, args_class = MlxLm::Models.get_classes({ "model_type" => "jamba" })
    assert_equal MlxLm::Models::Jamba::Model, model_class
    assert_equal MlxLm::Models::Jamba::ModelArgs, args_class
  end
end
