# Command line

[Documentation index](index.md)

Use `bundle exec mlx_lm --help` to list commands, or append `--help` to a command to see its options. Every command accepts `--model` or `--hf-path`. A local directory or previously cached Hugging Face ID works offline. Add `--download` and optionally `--revision REVISION` to fetch a checkpoint with the `hf` CLI.

In a source checkout, replace `bundle exec mlx_lm` with `bundle exec ruby exe/mlx_lm`. Installing the Python reference also adds a command named `mlx_lm` to the active virtual environment.

## Generate and chat

```bash
bundle exec mlx_lm generate --model ./model --prompt "Hello" --max-tokens 64 \
  --temp 0.7 --top-p 0.9 --top-k 40 --seed 42 --stop "END"
bundle exec mlx_lm chat --model ./model --system-prompt "Keep replies brief."
```

Use `--prompt -` to read standard input. A chat session accepts an initial `--prompt` and then reads one line per turn. Exit with `exit`, `quit`, a blank line or EOF. Checkpoint chat templates apply automatically. Use `--ignore-chat-template` for plain text.

| Option | Effect |
| --- | --- |
| `--max-tokens N` | Limit the response to N tokens. The default is 256, and −1 continues until a stop condition. |
| `--temp T`, `--temperature T` | Set the temperature. Zero selects greedy decoding. |
| `--top-p`, `--top-k`, `--min-p`, `--min-tokens-to-keep` | Filter candidate tokens during sampling. |
| `--xtc-probability`, `--xtc-threshold` | Configure exclusion of high-probability candidates. |
| `--repetition-penalty`, `--presence-penalty`, `--frequency-penalty` | Penalize recent tokens. Each has a corresponding `--…-context-size` option. |
| `--seed N` | Seed MLX random sampling. |
| `--stop TEXT` | End on a decoded marker. Repeat for several markers. |
| `--eos-token TOKEN` | Add a token ID or vocabulary token to the stop set. |
| `--adapter-path PATH` | Apply a saved adapter when loading the model. |
| `--draft-model PATH`, `--num-draft-tokens N` | Use speculative decoding with a compatible draft model. |
| `--prefill-step-size N`, `--max-kv-size N` | Chunk the input and limit ordinary KV caches. |
| `--kv-bits N`, `--kv-group-size N`, `--quantized-kv-start N` | Quantize eligible caches after the chosen offset. |
| `--verbose` | Include throughput and peak memory with `generate`. |

## Reuse a prefix

```bash
bundle exec mlx_lm cache_prompt --model ./model --prompt "Context goes here" \
  --ignore-chat-template --prompt-cache-file prefix.safetensors
bundle exec mlx_lm generate --model ./model --prompt " Continue the paragraph." \
  --prompt-cache-file prefix.safetensors
```

The second input is a suffix. Use the same model, tokenizer, adapter and revision for both calls.

## Convert and fine-tune

```bash
bundle exec mlx_lm convert --model ./model --mlx-path ./packed -q --q-bits 4 --q-group-size 64
bundle exec mlx_lm lora --model ./packed --data ./data --adapter-path ./adapter --train \
  --iters 100 --batch-size 2 --num-layers 4 --learning-rate 0.0001
bundle exec mlx_lm convert --model ./packed --adapter-path ./adapter \
  --mlx-path ./fused --dequantize --dtype float16
```

The output of `convert` must be a new directory. See [quantization](quantization.md) and [fine-tuning](lora.md) for recipes and datasets.

## Measure or serve a model

```bash
bundle exec mlx_lm benchmark --model ./model --prompt-tokens 256 --max-tokens 64
bundle exec mlx_lm perplexity --model ./model --prompt - --batch-size 256 < evaluation.txt
bundle exec mlx_lm server --model ./model --host 127.0.0.1 --port 8080
```

The benchmark writes JSON. Perplexity scores a single token sequence in chunks. See [the HTTP API](server.md) before exposing the service beyond localhost.
