# frozen_string_literal: true

require_relative "../test_helper"

class PromptCache032Test < Minitest::Test
  include ParityTestHelpers
  M = MLX::Core
  Cache = MlxLm::Cache

  def cache_with_tokens(count, cache = MlxLm::KVCache.new)
    k = M.arange(count, dtype: M.float32).reshape([1, 1, count, 1])
    cache.update_and_fetch(k, k)
    cache
  end

  def test_prompt_cache_round_trip_with_python
    Dir.mktmpdir do |dir|
      path = File.join(dir, "cache.safetensors")
      k = M.ones([1, 1, 5, 32], dtype: M.float16)
      kv = MlxLm::KVCache.new
      kv.update_and_fetch(k, k * 2)
      arrays = MlxLm::ArraysCache.new(2)
      arrays[1] = k
      arrays.prepare(lengths: [3])
      rotating = cache_with_tokens(5, MlxLm::RotatingKVCache.new(max_size: 4))
      cache = [kv, arrays, MlxLm::CacheList.new(kv.to_quantized(group_size: 32), rotating)]
      Cache.save_prompt_cache(path, cache, metadata: {"model" => "test"})
      info = python_eval(<<~PYTHON)
        import json
        import mlx.core as mx
        from mlx_lm.models.cache import load_prompt_cache, save_prompt_cache
        path = #{path.to_json}
        cache, metadata = load_prompt_cache(path, return_metadata=True)
        kv, arrays, pair = cache
        k, v = kv.keys_and_values()
        result = dict(model=metadata["model"], size=kv.size(), dtype=str(k.dtype),
                      bits=pair[0].bits, rotating=pair[1].max_size,
                      lengths=arrays.lengths.tolist(), first_empty=arrays[0] is None)
        kv.update_and_fetch(k, v)
        save_prompt_cache(path + ".py.safetensors", cache, metadata)
        print(json.dumps(result))
      PYTHON
      assert_equal({"model" => "test", "size" => 5, "dtype" => "mlx.core.float16", "bits" => 4,
        "rotating" => 4, "lengths" => [3], "first_empty" => true}, info)
      loaded, meta = Cache.load_prompt_cache(path + ".py.safetensors", return_metadata: true)
      assert_equal({"model" => "test"}, meta)
      assert_equal 10, loaded[0].size
      assert_equal M.float16, loaded[0].keys.dtype
      assert_equal 2.0, loaded[0].keys_and_values[1].mean.item
      assert_nil loaded[1][0]
      assert_equal [3], loaded[1].lengths.to_a
      assert_instance_of MlxLm::QuantizedKVCache, loaded[2][0]
      assert_instance_of MlxLm::RotatingKVCache, loaded[2][1]
      assert_equal 4, loaded[2][1].size
    end
  end

  def test_legacy_prompt_and_unknown_type
    Dir.mktmpdir do |dir|
      path = File.join(dir, "cache.safetensors")
      k = M.ones([1, 1, 4, 8])
      M.save_safetensors(path, {"layer.0.keys" => k, "layer.0.values" => k, "_meta_offsets" => M.array([4])})
      assert_equal 4, Cache.load_prompt_cache(path).first.offset
      M.save_safetensors(path, {"0.0" => k}, metadata: {"1.0" => "Object", "2.0" => ""})
      assert_raises(ArgumentError) { Cache.load_prompt_cache(path) }
    end
  end

  def test_rotating_prefill_and_trim
    full = cache_with_tokens(32)
    mask = MlxLm::Models.create_attention_mask(M.zeros([1, 1, 8]), full, window_size: 4)
    assert_equal [1, 33], mask.shape
    assert_equal 4, mask.sum.item
    c = cache_with_tokens(10, MlxLm::RotatingKVCache.new(max_size: 8))
    assert_equal [true, false, false, false, true, true, true, true], c.make_mask(1, window_size: 5).to_a
    x = M.full([1, 1, 1, 1], 10.0)
    c.update_and_fetch(x, x)
    assert_equal (3..10).to_a, c.temporal_order.first.to_a.flatten
    assert_equal [true, true, false, false, false, true, true, true], c.make_mask(1, window_size: 5).to_a
    assert_equal 0, Cache.trim_prompt_cache([full, c], 2)
    assert_equal 32, full.size
    assert_equal 3, Cache.trim_prompt_cache([full], 3)
    assert_equal 29, full.keys_and_values.first.shape[2]
    mask = c.make_mask(3, window_size: 5)
    values = M.full([1, 1, 3, 1], 11.0)
    keys, = c.update_and_fetch(values, values)
    assert_equal [3, keys.shape[2]], mask.shape
    assert_equal [5, 5, 5], mask.sum(-1).to_a
  end

  def test_batch_padding_filter_extension_and_extract
    batch = MlxLm::BatchKVCache.new(left_padding: [2, 3, 4])
    initial = batch.offset
    k = M.ones([3, 1, 4, 8], dtype: M.float16)
    batch.update_and_fetch(k, k)
    assert_equal [-2, -3, -4], initial.to_a
    batch.filter([0, 1])
    assert_equal [2, 1, 2, 8], batch.keys.shape
    assert_equal [[true, true, true], [false, true, true]], batch.make_mask(1).reshape([2, 3]).to_a
    batch.extend(MlxLm::KVCache.merge(Array.new(3) { MlxLm::KVCache.new }))
    assert_equal [2, 1, 0, 0, 0], batch.offset.to_a
    assert_equal M.float16, batch.keys.dtype
    batch.prepare(right_padding: [2, 0, 1, 0, 2])
    x = M.full([5, 1, 3, 8], 4.0, dtype: M.float16)
    batch.update_and_fetch(x, x)
    batch.finalize
    assert_equal [3, 4, 2, 3, 1], batch.offset.to_a
    assert_equal [1, 1, 3, 8], batch.extract(0).keys.shape
    assert_equal 4.0, batch.extract(2).keys.mean.item
  end

  def test_rotating_batch_masks_and_serialization
    batch = MlxLm::BatchRotatingKVCache.new(max_size: 4, left_padding: [2, 0])
    k = M.ones([2, 1, 4, 8])
    batch.update_and_fetch(k, k)
    assert_equal [true, false, true, true], batch.make_mask(1)[0].to_a.flatten
    assert_equal [false, true, true, true, false, false, false], batch.make_mask(4)[0, 0, 0].to_a
    step = M.full([2, 1, 1, 8], 2.0)
    batch.update_and_fetch(step, step)
    assert batch.rotated
    Dir.mktmpdir do |dir|
      path = File.join(dir, "batch.safetensors")
      Cache.save_prompt_cache(path, [batch])
      restored = Cache.load_prompt_cache(path).first
      assert restored.rotated
      assert_equal [3, 5], restored.offset.to_a
      assert_equal 2.0, restored.extract(0).keys[0, 0, -1, 0].item
      assert_equal 5, restored.extract(1).offset
    end
  end

  def test_arrays_cache_and_mixed_list
    c = MlxLm::ArraysCache.new(2, left_padding: [1])
    c[0] = M.ones([1, 4])
    c.prepare(lengths: [3])
    assert_equal [[false, true, true, false]], c.make_mask(4).to_a
    c.extend(MlxLm::ArraysCache.merge([MlxLm::ArraysCache.new(2), MlxLm::ArraysCache.new(2)]))
    assert_equal [3, 4], c[0].shape
    assert_equal 0.0, c[0][1].sum.item
    c.filter([1, 0])
    assert_equal [0, 1], c.left_padding.to_a
    assert_equal [0, 3], c.lengths.to_a
    one = MlxLm::CacheList.new(c.extract(1), cache_with_tokens(3))
    two = MlxLm::CacheList.new(c.extract(0), cache_with_tokens(5))
    merged = MlxLm::CacheList.merge([one, two])
    assert_equal [3, 5], merged[1].offset.to_a
    assert_equal [0.0, 1.0, 2.0], merged.extract(0)[1].keys.to_a.flatten
  end

  def test_token_buffer_trie_and_prompt_reuse
    buffer = MlxLm::TokenBuffer.new
    short = buffer.update_and_fetch([1, 2])
    buffer.update_and_fetch(M.arange(260))
    assert_equal [1, 2], short.to_a
    assert_equal 262, buffer.size
    assert_equal 259, buffer.tokens[-1].item

    trie = MlxLm::PromptTrie.new
    trie.add(:a, [1], "one")
    trie.add(:a, [1, 2, 3], "three")
    result = trie.search(:a, [1, 2, 4])
    assert_equal [1], result.shorter
    assert_equal [1, 2, 3], result.longer
    assert_equal 2, result.common_prefix
    assert_nil trie.search(:b, [1]).exact
    assert_equal "one", trie.pop(:a, [1])
    assert_equal "three", trie.get(:a, [1, 2, 3])

    store = MlxLm::LRUPromptCache.new(max_size: 2)
    store.insert_cache(:a, [1], [cache_with_tokens(1)])
    store.insert_cache(:a, [1, 2, 3], [cache_with_tokens(3)], cache_type: "system")
    assert_equal 1, store.size
    assert_equal 1, store.stats_by_type["system"]["n_sequences"]
    cache, rest = store.fetch_nearest_cache(:a, [1, 2, 4])
    assert_equal [4], rest
    assert_equal 2, cache.first.offset
    cache.first.update_and_fetch(M.ones([1, 1, 1, 1]), M.ones([1, 1, 1, 1]))
    exact, = store.fetch_nearest_cache(:a, [1, 2, 3])
    assert_equal [0, 1, 2], exact.first.keys_and_values.first.to_a.flatten
    store.trim_to(n_bytes: 0)
    assert_equal 0, store.size
    assert_equal 0, store.nbytes
  end
end
