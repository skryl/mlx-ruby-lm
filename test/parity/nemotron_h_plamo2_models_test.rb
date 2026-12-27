# frozen_string_literal: true

require_relative "../test_helper"
require_relative "../../lib/mlx_lm/models/nemotron_h"
require_relative "../../lib/mlx_lm/models/plamo2"

class NemotronHPlamo2ModelsTest < Minitest::Test
  include ParityTestHelpers

  def setup
    @mx = MLX::Core
  end

  def test_nemotron_h_construct_forward_shape_sanitize_mapping_and_cache
    args = MlxLm::Models::NemotronH::ModelArgs.from_dict({
      "model_type" => "nemotron_h",
      "vocab_size" => 83,
      "hidden_size" => 32,
      "intermediate_size" => 64,
      "num_hidden_layers" => 2,
      "max_position_embeddings" => 128,
      "num_attention_heads" => 4,
      "num_key_value_heads" => 2,
      "attention_bias" => false,
      "mamba_num_heads" => 4,
      "mamba_head_dim" => 8,
      "conv_kernel" => 3,
      "layer_norm_epsilon" => 1e-5,
      "hybrid_override_pattern" => ["M", "*", "E"],
      "ssm_state_size" => 4,
      "n_groups" => 2,
      "n_routed_experts" => 2,
      "num_experts_per_tok" => 1,
      "moe_intermediate_size" => 8,
    })

    model = MlxLm::Models::NemotronH::Model.new(args)
    @mx.eval(*MLX::Utils.tree_flatten(model.parameters).map { |_, value| value })

    tokens = @mx.array([[1, 2, 3]], dtype: @mx.int32)
    output = model.call(tokens)
    @mx.eval(output)
    assert_equal [1, 3, 83], output.shape

    expert0 = @mx.array([[1.0, 2.0], [3.0, 4.0]], dtype: @mx.float32)
    expert1 = @mx.array([[5.0, 6.0], [7.0, 8.0]], dtype: @mx.float32)
    conv_weight = @mx.array((0...24).to_a, dtype: @mx.float32).reshape([4, 1, 6])
    weights = {
      "backbone.layers.2.mixer.experts.0.up_proj.weight" => expert0,
      "backbone.layers.2.mixer.experts.1.up_proj.weight" => expert1,
      "backbone.layers.0.mixer.in_proj.weight" => @mx.zeros([32, 32]).astype(@mx.float32),
      "backbone.layers.0.mixer.conv1d.weight" => conv_weight,
      "backbone.layers.0.norm.weight" => @mx.ones([32]).astype(@mx.float32),
      "backbone.norm_f.weight" => @mx.ones([32]).astype(@mx.float32),
    }

    sanitized = model.sanitize(weights)
    stacked_experts = sanitized.fetch("backbone.layers.2.mixer.switch_mlp.fc1.weight")
    mapped_conv = sanitized.fetch("backbone.layers.0.mixer.conv1d.weight")
    @mx.eval(stacked_experts, mapped_conv)

    refute sanitized.key?("backbone.layers.2.mixer.experts.0.up_proj.weight")
    refute sanitized.key?("backbone.layers.2.mixer.experts.1.up_proj.weight")
    assert sanitized.key?("backbone.layers.0.mixer.in_proj.weight")
    assert sanitized.key?("backbone.layers.0.norm.weight")
    assert sanitized.key?("backbone.norm_f.weight")
    assert_equal [2, 2, 2], stacked_experts.shape
    assert_equal expert0.to_a, stacked_experts[0].to_a
    assert_equal expert1.to_a, stacked_experts[1].to_a
    assert_equal [4, 6, 1], mapped_conv.shape
    assert_equal conv_weight.swapaxes(1, 2).to_a, mapped_conv.to_a

    cache = model.make_cache
    assert_equal 3, model.layers.length
    assert_equal 2, cache.length
    assert_instance_of MlxLm::ArraysCache, cache.first
    assert_instance_of MlxLm::KVCache, cache.last
    # A cached attention pass may accumulate float32 values in a different order.
    cached = model.call(tokens, cache: cache)
    assert_equal output.shape, cached.shape
    assert_equal output.dtype, cached.dtype
    assert_arrays_close(output.to_a, cached.to_a, atol: 1e-6, msg: "Nemotron-H cached logits")
    assert_equal tokens.shape.last, cache.last.offset
  end
end

class NemotronHPlamo2ModelsPlamo2Test < Minitest::Test
  def setup
    @mx = MLX::Core
  end

  def test_plamo2_construct_forward_shape_sanitize_mapping_and_cache
    args = MlxLm::Models::Plamo2::ModelArgs.from_dict({
      "model_type" => "plamo2",
      "hidden_size" => 32,
      "num_hidden_layers" => 3,
      "rms_norm_eps" => 1e-5,
      "tie_word_embeddings" => true,
      "num_attention_heads" => 4,
      "num_key_value_heads" => 2,
      "hidden_size_per_head" => 8,
      "max_position_embeddings" => 128,
      "attention_window_size" => 16,
      "mamba_d_conv" => 3,
      "mamba_step" => 2,
      "mamba_num_heads" => 4,
      "mamba_d_state" => 8,
      "mamba_enabled" => true,
      "intermediate_size" => 64,
      "vocab_size" => 71,
    })

    model = MlxLm::Models::Plamo2::Model.new(args)
    @mx.eval(*MLX::Utils.tree_flatten(model.parameters).map { |_, value| value })

    tokens = @mx.array([[1, 2, 3]], dtype: @mx.int32)
    output = model.call(tokens)
    @mx.eval(output)
    assert_equal [1, 3, 71], output.shape

    prefix = "model.layers.layers.0"
    gate_up = @mx.array((0...16).to_a, dtype: @mx.float32).reshape([8, 2])
    conv_weight = @mx.array((0...24).to_a, dtype: @mx.float32).reshape([4, 1, 6])
    weights = {
      "#{prefix}.mlp.gate_up_proj.weight" => gate_up,
      "#{prefix}.mlp.down_proj.weight" => @mx.zeros([2, 4]),
      "#{prefix}.mixer.in_proj.weight" => @mx.zeros([64, 32]),
      "#{prefix}.mixer.conv1d.weight" => conv_weight,
      "#{prefix}.pre_mixer_norm.weight" => @mx.ones([32]),
      "#{prefix}.pre_mlp_norm.weight" => @mx.ones([32]),
      "model.norm.weight" => @mx.ones([32]),
    }
    sanitized = model.sanitize(weights)
    assert_equal weights.keys, sanitized.keys
    assert_same gate_up, sanitized.fetch("#{prefix}.mlp.gate_up_proj.weight")
    conv = sanitized.fetch("#{prefix}.mixer.conv1d.weight")
    assert_equal [4, 6, 1], conv.shape
    assert_equal conv_weight.swapaxes(1, 2).to_a, conv.to_a
    assert_equal [true, false, true], model.layers.map(&:is_mamba)
    assert_equal [128, 32], model.layers.first.mlp.gate_up_proj.weight.shape
    cache = model.make_cache
    assert_equal [MlxLm::ArraysCache, MlxLm::KVCache, MlxLm::ArraysCache], cache.map(&:class)
    model.call(tokens, cache: cache)
    assert_equal [1, 2, 32], cache.first[0].shape
    assert_equal [1, 4, 8, 8], cache.first[1].shape
    assert_equal 3, cache[1].offset
  end
end

class NemotronHPlamo2ModelsModelsRegisteredAndResolveTest < Minitest::Test
  def test_models_registered_and_resolve
    assert MlxLm::Models::REGISTRY.key?("nemotron_h"), "nemotron_h should be registered"
    assert MlxLm::Models::REGISTRY.key?("plamo2"), "plamo2 should be registered"

    model_class, args_class = MlxLm::Models.get_classes({ "model_type" => "nemotron_h" })
    assert_equal MlxLm::Models::NemotronH::Model, model_class
    assert_equal MlxLm::Models::NemotronH::ModelArgs, args_class

    model_class, args_class = MlxLm::Models.get_classes({ "model_type" => "plamo2" })
    assert_equal MlxLm::Models::Plamo2::Model, model_class
    assert_equal MlxLm::Models::Plamo2::ModelArgs, args_class
  end
end
