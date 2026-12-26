# Evaluation and conversion

[Documentation index](index.md)

## Perplexity

```ruby
require "mlx_lm"

model, tokenizer = MlxLm.load("./model")
tokens = tokenizer.encode(File.read("evaluation.txt"))
p MlxLm::Perplexity.log_likelihood(model, tokens, batch_size: 256)
p MlxLm::Perplexity.compute(model, tokens, batch_size: 256)
```

Use at least two token IDs. The first token provides context. `log_likelihood` sums the log probability of each subsequent token in float32. `compute` exponentiates the negative mean. Here `batch_size` sets the number of consecutive predictions to evaluate per forward pass. The cache carries context across chunks. Omitting the option scores the entire sequence at once.

```bash
bundle exec mlx_lm perplexity --model ./model --prompt - --batch-size 256 < evaluation.txt
```

## Benchmarking

```ruby
model, tokenizer, config = MlxLm.load("./model", return_config: true)
p MlxLm::Benchmark.model_stats(model)
p MlxLm::Benchmark.measure_generation(
  model, prompt_tokens: 256, gen_tokens: 64, vocab_size: config.fetch("vocab_size")
)
```

Supply the actual vocabulary size. Multimodal checkpoints may keep it under `text_config`. The benchmark generates a random prompt, evaluates prefill, then measures cached greedy decoding. It forces device evaluation before taking timestamps. The result contains token counts, elapsed seconds and tokens per second for each stage. Model statistics include logical parameter count, storage bytes, bits per weight and layer count.

```bash
bundle exec mlx_lm benchmark --model ./model --prompt-tokens 256 --max-tokens 64
```

`MlxLm::MLXLM.new("./model", max_tokens: 128)` is a small wrapper for repeated evaluation. It exposes `model`, `tokenizer`, `tokenizer_name`, `generate` and `stream_generate`.

## Convert weights

```ruby
MlxLm.convert("./model", mlx_path: "./model-bf16", dtype: "bfloat16")
MlxLm.convert("./model", mlx_path: "./model-mixed", quantize: true,
              q_group_size: 64, quant_predicate: "mixed_4_6")
```

Choose a fresh destination for every run. `MlxLm.convert` delegates to `ConvertUtils.convert`. It loads the checkpoint lazily and writes the converted weights, index, config and tokenizer. See [quantization](quantization.md) for packed formats and per-layer rules. See [adapter fusion](lora.md#remove-or-fuse-updates) to merge an existing adapter.
