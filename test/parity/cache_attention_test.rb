# frozen_string_literal: true

require_relative "../test_helper"

class CacheAttentionTest < Minitest::Test
  MX = MLX::Core
  Models = MlxLm::Models

  def test_attention_respects_trim_capacity_and_retained_views
    actual = MlxLm::KVCache.new
    reference = MlxLm::KVCache.new
    step = MlxLm::KVCache::STEP
    previous = initial_values = nil
    # A partial block, a replacement at the end, then growth across the boundary.
    [[0, step - 1], [3, 1], [0, 4], [0, 1]].each_with_index do |(trim, length), i|
      [actual, reference].each { |cache| cache.trim(trim) }
      q = MX.ones([1, 4, length, 16]) * (i + 1)
      k = MX.arange(length * 32, dtype: MX.float32).reshape(1, 2, length, 16) / (length * 32)
      v = k + i
      mask = reference.make_mask(length)
      keys, values = reference.update_and_fetch(k, v)
      expected = Models.scaled_dot_product_attention(q, keys, values, scale: 0.25, mask: mask)
      output = Models.update_and_attend(q, k, v, cache: actual, scale: 0.25, mask: mask)
      assert MX.array_equal(expected, output)
      assert_equal reference.offset, actual.offset
      live_keys, live_values = actual.keys_and_values
      assert MX.array_equal(keys, live_keys)
      assert MX.array_equal(values, live_values)
      if previous
        assert MX.array_equal(previous, initial_values)
      else
        previous = live_values
        initial_values = v
      end
    end
  end

  def test_capacity_fit_updates_keep_buffer_identity_and_pending_views
    cache = MlxLm::KVCache.new
    x = MX.ones([1, 1, 2, 8])
    Models.update_and_attend(x, x, x, cache: cache, scale: 0.35)
    keys, values = cache.keys, cache.values
    old_keys, old_values = cache.keys_and_values
    cache.trim(1)
    result = Models.update_and_attend(x, x + 1, x + 2, cache: cache, scale: 0.35)
    MX.eval(result)
    assert_same keys, cache.keys
    assert_same values, cache.values
    assert_equal 3, cache.offset
    assert MX.array_equal(old_keys, x)
    assert MX.array_equal(old_values, x)
    assert MX.array_equal(keys[:ellipsis, 1...3, :all], x + 1)
    assert MX.array_equal(values[:ellipsis, 1...3, :all], x + 2)

    calls = []
    cache.define_singleton_method(:append) do |*args|
      calls << args.last
      super(*args)
    end
    Models.update_and_attend(x, x, x, cache: cache, scale: 0.35)
    assert_equal [5, 5], calls
  end

  def test_custom_update_and_prefix_hooks_still_run
    x = MX.ones([1, 1, 3, 16])
    cache = MlxLm::KVCache.new
    calls = []
    cache.define_singleton_method(:update_and_fetch) do |k, v|
      calls << :update
      super(k, v + 1)
    end
    cache.define_singleton_method(:keys_and_values) do
      calls << :prefix
      super()
    end
    out = Models.update_and_attend(x, x, x, cache: cache, scale: 0.25)
    assert_equal %i[update prefix], calls
    assert MX.allclose(out, x + 1)
  end

  def test_concatenating_and_rotating_caches_manage_their_own_storage
    x = MX.ones([1, 1, 1, 16])
    [MlxLm::ConcatenateKVCache.new, MlxLm::RotatingKVCache.new(max_size: 3)].each do |cache|
      4.times do
        out = Models.update_and_attend(x, x, x, cache: cache, scale: 0.25)
        assert MX.allclose(out, x)
      end
      assert_equal 4, cache.offset
    end
  end
end
