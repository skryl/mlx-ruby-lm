# Ruby API

[Documentation index](index.md)

```ruby
require "mlx_lm"

model, tokenizer, config = MlxLm.load("./model", return_config: true)
prompt = tokenizer.apply_chat_template([{role: "user", content: "Name three planets."}])
puts MlxLm.generate(model, tokenizer, prompt, max_tokens: 30)

MlxLm.stream_generate(model, tokenizer, prompt, max_tokens: 30).each do |response|
  print response.text
end
puts

results = MlxLm.batch_generate(model, tokenizer, ["A short story", "An exercise"], max_tokens: [24, 48])
puts results
```

These entry points forward to `LoadUtils.load` and `Generate`. `MlxLm.convert` forwards to `ConvertUtils.convert`. Existing module-qualified calls remain available.

| API | What it does |
| --- | --- |
| [`LoadUtils`](loading-tokenization.md) | Resolve a checkpoint, load models and tokenizers, save shards, apply adapters and configure sharding. |
| [`TokenizerWrapper` and `ChatTemplate`](loading-tokenization.md) | Encode tokens, render messages, decode streams and detect structural markers. |
| [`Generate` and `BatchGenerator`](generation-sampling.md) | Run prefill, single-request, speculative and continuous batched decoding. |
| [`SampleUtils`](generation-sampling.md) | Configure samplers, token bias and penalties. |
| [`Cache` and `LRUPromptCache`](cache.md) | Create, persist, batch and reuse per-layer states. |
| [`Quantize`](quantization.md) | Choose packed formats, quantize or expand weights, count logical parameters and measure bits per weight. |
| [`Tuner`](lora.md) | Load local datasets, fit or evaluate adapters, remove or merge updates. |
| [`Benchmark`, `Perplexity` and `ConvertUtils`](evaluation-conversion.md) | Measure speed, score text or convert a local checkpoint. |
| [`Server`](server.md) | Run a local HTTP server or call its request and response handlers directly. |
| [`Models`](models.md) | Inspect the registry and resolve architecture classes. |

## Resolve a model without loading its weights

```ruby
config = MlxLm::LoadUtils.load_config("./model")
model_class, args_class = MlxLm::Models.get_classes(config)
args = args_class.from_dict(config)
p [model_class, args.model_type]
```

A custom class resolver passed to `load_model` must return the model class followed by its argument class. Model-specific forward signatures, sanitization, masking and cache contracts are covered in [model internals](model-internals.md).
