# frozen_string_literal: true

require_relative "../test_helper"

class GPUTraceCacheTest < Minitest::Test
  MX = MLX::Core
  Models = MlxLm::Models
  Cache = Models::Shared::GPUTraceCache

  def test_cache_evicts_oldest_configuration_and_resets_on_generation_change
    cache = Cache.new
    first = cache.fetch(0, 0) { Object.new }
    assert_same first, cache.fetch(0, 0) { flunk "Unexpected retrace" }
    second = cache.fetch(0, 1) { Object.new }
    2.upto(Cache::LIMIT) { |i| cache.fetch(0, i) { Object.new } }
    assert_same second, cache.fetch(0, 1) { flunk "Evicted a newer graph" }
    replacement = cache.fetch(0, 0) { Object.new }
    refute_same first, replacement
    refute_same replacement, cache.fetch(1, 0) { Object.new }
  end

  def test_key_matches_core_and_leaves_custom_operands_and_transforms_eager
    assert_nil Cache.key(1.0)
    assert_nil Cache.key(MX.array([1, 2], dtype: MX.int32))

    x = MX.ones([1, 2, 8])
    expected = MX.gpu_compile_key(x) if MX.respond_to?(:gpu_compile_key)
    assert_same expected, Cache.key(x)
    custom = x.dup
    custom.define_singleton_method(:marker) { true }
    assert_nil Cache.key(custom)
    assert MX.array_equal(MLX::NN.silu(x) * 0.5, Models::Activations.swiglu(x, 0.5))
    keys = []
    loss = lambda do |input|
      keys << Cache.key(input)
      Models::Activations.swiglu(input, input).sum
    end
    gradient = MX.grad(loss).call(x)
    assert_equal x.shape, gradient.shape
    refute_empty keys
    assert keys.all?(&:nil?)
  end

  def test_runtime_compile_toggle_preserves_activations_and_projections
    x = MX.ones([1, 2, 8])
    mlp = Models::Shared::GatedMLP.new(8, 16)
    run = lambda do
      results = [Models::Activations.swiglu(x, x), mlp.call(x)]
      MX.eval(*results)
      results
    end
    generation = Cache.key(x)
    before = run.call
    if generation
      begin
        MX.disable_compile
        assert_nil Cache.key(x)
        before.zip(run.call) do |expected, actual|
          assert_operator MX.abs(expected - actual).max.item, :<=, 1e-6
        end
      ensure
        MX.enable_compile
      end
      assert_operator Cache.key(x), :>, generation
    end
    before.zip(run.call) { |expected, actual| assert MX.array_equal(expected, actual) }
  end
end
