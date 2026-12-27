$LOAD_PATH.unshift File.expand_path("../../lib", __dir__)

require "mlx"
require "minitest/autorun"

require_relative "../../lib/mlx_lm/model_args"
require_relative "../../lib/mlx_lm/models"
require_relative "../../lib/mlx_lm/models/cache"
require_relative "../../lib/mlx_lm/models/rwkv7"

class Rwkv7ModelRwkv7Test < Minitest::Test
  def setup
    @mx = MLX::Core
  end

  def test_time_mixing_matches_step_outputs_and_final_state
    rwkv = MlxLm::Models::Rwkv7
    # The upstream Metal kernel stores head_dim / 32 values per SIMD lane.
    # Exercise the full-width path and Ruby's small-head implementation.
    [4, 32].each do |dim|
      @mx.random_seed(19)
      inputs = Array.new(6) { @mx.random_uniform([2, 3, 2, dim], -0.2, 0.2, @mx.float32) }
      state = @mx.random_uniform([2, 2, dim, dim], -0.2, 0.2, @mx.float32)
      output, final_state = rwkv.wkv7_kernel(*inputs, state)
      steps = Array.new(3) do |i|
        y, state = rwkv.wkv7_step_ops(*inputs.map { |x| x[:all, i] }, state)
        @mx.squeeze(y, -1)
      end
      assert_operator (output - @mx.stack(steps, 1)).abs.max.item, :<, 1e-5
      assert_operator (final_state - state).abs.max.item, :<, 1e-5
    end
  end

  def test_full_width_time_mixing_gradients_match_individual_steps
    rwkv = MlxLm::Models::Rwkv7
    @mx.random_seed(43)
    inputs = Array.new(6) { @mx.random_uniform([1, 3, 1, 32], -0.2, 0.2, @mx.float32) }
    initial = @mx.random_uniform([1, 1, 32, 32], -0.2, 0.2, @mx.float32)
    steps = lambda do |xs, state|
      outputs = Array.new(3) do |i|
        y, state = rwkv.wkv7_step_ops(*xs.map { |x| x[:all, i] }, state)
        y
      end
      @mx.stack(outputs, 1).sum + state.sum
    end
    batched = lambda do |xs, state|
      output, carry = rwkv.wkv7_kernel(*xs, state)
      output.sum + carry.sum
    end
    expected, actual = [steps, batched].map do |loss|
      @mx.grad(->(state) { loss.call(inputs, state) }).call(initial)
    end
    assert_operator (actual - expected).abs.max.item, :<, 1e-5
    expected, actual = [steps, batched].map do |loss|
      @mx.grad(->(r) { loss.call([r, *inputs.drop(1)], initial) }).call(inputs.first)
    end
    assert_operator (actual - expected).abs.max.item, :<, 1e-5
  end

  def test_rwkv7_construct_forward_shape_sanitize_and_cache
    args = MlxLm::Models::Rwkv7::ModelArgs.from_dict({
      "model_type" => "rwkv7",
      "vocab_size" => 67,
      "hidden_size" => 32,
      "intermediate_size" => 64,
      "norm_eps" => 1e-5,
      "head_dim" => 8,
      "num_hidden_layers" => 2,
      "a_low_rank_dim" => 8,
      "v_low_rank_dim" => 8,
      "gate_low_rank_dim" => 8,
      "decay_low_rank_dim" => 8,
      "tie_word_embeddings" => false,
    })

    model = MlxLm::Models::Rwkv7::Model.new(args)
    @mx.eval(*MLX::Utils.tree_flatten(model.parameters).map { |_, value| value })

    tokens = @mx.array([[1, 2, 3]], dtype: @mx.int32)
    output = model.call(tokens)
    @mx.eval(output)
    assert_equal [1, 3, 67], output.shape
    assert_equal 2, model.layers.length

    vector = @mx.arange(0, 32, 1, @mx.float32)
    weights = {
      "model.layers.0.attn.k_k" => vector,
      "model.layers.0.attn.k_a" => vector,
      "model.layers.0.attn.g_norm.weight" => vector,
      "model.layers.0.attn.g_norm.bias" => vector,
      "model.layers.0.ffn.x_k" => vector,
    }
    sanitized = model.sanitize(weights)
    weights.keys.take(4).each do |name|
      assert_equal [4, 8], sanitized.fetch(name).shape
      assert_equal vector.reshape(4, 8).to_a, sanitized.fetch(name).to_a
    end
    assert_equal [32], sanitized.fetch("model.layers.0.ffn.x_k").shape

    cache = model.make_cache
    assert_equal 2, cache.length
    assert_instance_of MlxLm::ArraysCache, cache[0]
    assert_instance_of MlxLm::ArraysCache, cache[1]
    model.call(tokens, cache: cache)
    assert_equal [[1, 1, 32], [1, 4, 8, 8], [1, 1, 32]], cache.first.cache.map(&:shape)
  end
end

class Rwkv7ModelTest < Minitest::Test
  def test_rwkv7_registered_and_resolve
    assert MlxLm::Models::REGISTRY.key?("rwkv7"), "rwkv7 should be registered"

    model_class, args_class = MlxLm::Models.get_classes({ "model_type" => "rwkv7" })
    assert_equal MlxLm::Models::Rwkv7::Model, model_class
    assert_equal MlxLm::Models::Rwkv7::ModelArgs, args_class
  end
end
