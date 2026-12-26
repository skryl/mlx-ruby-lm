# Generation and sampling

[Documentation index](index.md)

## Decode one prompt

```ruby
require "mlx_lm"

model, tokenizer = MlxLm.load("./model")
sampler = MlxLm::SampleUtils.make_sampler(temp: 0.7, top_p: 0.95, top_k: 40, min_p: 0.02)
processors = MlxLm::SampleUtils.make_logits_processors(
  repetition_penalty: 1.1, repetition_context_size: 64, frequency_penalty: 0.2
)
MlxLm.stream_generate(
  model, tokenizer, "A small island", sampler: sampler, logits_processors: processors,
  max_tokens: 96, stop_words: ["\n\n"], prefill_step_size: 512
).each do |part|
  print part.text
end
```

A prompt can be a string, a Ruby array of token IDs or an MLX array. If it is already a rendered chat prompt, passing token IDs avoids a second pass through the tokenizer. `generate` collects the stream and returns a string. Use `verbose: true` to print text, throughput and peak memory.

Each `GenerationResponse` carries `text`, `token`, `logprobs`, `from_draft`, `prompt_tokens`, `generation_tokens`, `prompt_tps`, `generation_tps`, `peak_memory` in GB and `finish_reason`. The final part reports `"length"` at the token limit or `"stop"` on EOS or a stop string. Partial text markers are buffered across tokens. A stop marker is excluded from the text.

`max_tokens: -1` continues until a stop condition. For prefill alone, use `Generate.generate_step(..., max_tokens: 0)` with a prompt cache and consume the enumerator. See [cache reuse](cache.md).

## Low-level control

`Generate.generate_step(prompt_ids, model, ...)` yields `[token_id, logprobs]`. Options include a native `stream:`, `prompt_cache:`, `max_kv_size:`, `kv_bits:`, `kv_group_size:`, `quantized_kv_start:` and a `prompt_progress_callback:` that receives the completed and total input token counts.

A model supporting `input_embeddings:` can take an embedding matrix shaped `[length, hidden_size]` with matching prompt IDs or an empty prompt. Speculative decoding requires a compatible vocabulary and trimmable caches for the target and draft models.

```ruby
draft, = MlxLm.load("./draft")
MlxLm.stream_generate(model, tokenizer, "A small island", draft_model: draft,
                       num_draft_tokens: 3, max_tokens: 48).each do |part|
  print part.text
end
```

`Generate.speculative_generate_step` yields `[token_id, logprobs, from_draft]`. The target verifies candidates in one forward pass and both caches roll back rejected tokens. Custom `prompt_cache:` values concatenate the target and draft cache lists in that order.

## Sampling

- `temp: 0.0` selects greedy decoding. For positive temperatures the sampler applies top-p, min-p, XTC and top-k filters in that order when enabled.
- `top_p` sums probability mass in float32 and keeps ties at the threshold. `min_tokens_to_keep` bounds how many candidates min-p may remove. A positive `top_k` must be smaller than the vocabulary.
- `xtc_probability` and `xtc_threshold` control exclusion of high-probability candidates. Pass `xtc_special_tokens:` for exceptions.
- `make_logits_processors` accepts `logit_bias:`, repetition, presence and frequency penalties. Each penalty has a separate context size. Bias keys may be integer IDs or numeric strings.

## Batched and continuous generation

```ruby
batch = MlxLm.batch_generate(
  model, tokenizer, ["An ocean", "A forest"], max_tokens: [16, 32],
  return_token_ids: true, return_prompt_caches: true
)
p batch.texts
p batch.stats.generation_tps
```

The plain call returns an array of strings in input order. Request `return_stats:`, `return_token_ids:`, `return_logprobs:` or `return_prompt_caches:` for a `BatchResponse` with the requested metadata. `Generate.stream_batch_generate` yields an input index and a generation response per item.

For continuous admission, create a `BatchGenerator` and call `insert` with token arrays. `insert_segments` preserves segment boundaries for prefill. `next` returns progress records and generated tokens. `remove` and `extract_cache` allow continuation elsewhere. Call `close` in an `ensure` block to restore device limits. Batched models need mergeable layer caches and padding-aware masks.
