# Prompt and layer caches

[Documentation index](index.md)

## Prefill once

```ruby
require "mlx_lm"

model, tokenizer = MlxLm.load("./model")
prefix = tokenizer.encode("Background information.")
cache = MlxLm::Cache.make_prompt_cache(model)
MlxLm::Generate.generate_step(prefix, model, max_tokens: 0, prompt_cache: cache).each {}
MlxLm::Cache.save_prompt_cache("prefix.safetensors", cache, metadata: {"model" => "./model"})
```

The low-level generator is lazy. Consuming the enumerator with `max_tokens: 0` evaluates the prompt without returning a generated token. Loading a saved prefix restores its layers and offsets.

```ruby
cache, metadata = MlxLm::Cache.load_prompt_cache("prefix.safetensors", return_metadata: true)
suffix = tokenizer.encode(" What follows?", add_special_tokens: false)
puts MlxLm.generate(model, tokenizer, suffix, prompt_cache: cache, max_tokens: 48)
```

Generation mutates a supplied cache. To branch from a common prefix, use `cache.map(&:dup)`. Reuse a cache only with the same model weights, adapters, template and tokenizer.

## Cache types

`Cache.make_prompt_cache(model, max_kv_size: nil)` uses the model's own `make_cache` when available. Otherwise it creates one ordinary KV cache per layer. A size limit converts ordinary entries into rotating caches and preserves specialized entries.

| Type | Behavior |
| --- | --- |
| `KVCache` | Grows in blocks and trims the tail by moving the logical offset. |
| `ConcatenateKVCache` | Concatenates exact-length states on each update. |
| `QuantizedKVCache` | Stores packed keys and values, scales and biases. Convert from an ordinary cache with `to_quantized(group_size: 64, bits: 4)`. |
| `RotatingKVCache` | Retains a fixed prefix and a rotating window. Its constructor accepts `max_size:` and `keep:`. |
| `ChunkedKVCache` | Tracks a retained chunk and its absolute start position. |
| `BatchKVCache` and `BatchRotatingKVCache` | Track per-sequence offsets and left padding, with merge, filter, extend and extract operations. |
| `ArraysCache` | Stores recurrent states, with optional left padding and lengths for variable-size batches. |
| `CacheList` | Combines heterogeneous layers or sublayers. |

Use `Cache.can_trim_prompt_cache(cache)` before speculative rollback. `Cache.trim_prompt_cache(cache, count)` returns the number of tokens removed. A composite cache can be trimmed only when all its entries support trimming.

## Persistence and prompt reuse

The native safetensors format stores nested state, per-layer types, scalar tags and optional string metadata. It preserves packed and half-precision arrays. The loader recognizes earlier Ruby files with `_meta_offsets` and restores their KV offsets. Passing the model as the second argument allows legacy files to use the model's layer count.

`MlxLm::LRUPromptCache.new(max_size: 10, max_bytes: limit)` stores snapshots by model key and token sequence. `insert_cache` accepts a `cache_type:` of `"system"`, `"user"` or `"assistant"`. `fetch_nearest_cache(model_key, tokens)` returns an independent cache and a token suffix. Exact matches have an empty suffix. A longer cached prefix may be trimmed for a related request. Check usage with `nbytes` and `stats_by_type` or evict entries with `trim_to`.
