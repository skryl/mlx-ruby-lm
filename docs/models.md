# Model coverage

[Documentation index](index.md)

The registry resolves all 126 architecture keys and 12 aliases in the pinned [MLX LM v0.32.2 release](https://github.com/ml-explore/mlx-lm/tree/v0.32.2). The Ruby runtime uses MLX 0.33.0. Most applications can load a directory containing the model's config, tokenizer and safetensors directly.

```ruby
require "mlx_lm"

model, tokenizer = MlxLm.load("./model")
puts MlxLm.generate(model, tokenizer, "Once upon a time", max_tokens: 48)
```

## What the tests cover

- The inventory checks the Python filenames, Ruby classes and configuration aliases. The ONNX suite exercises compatibility and export on a small configuration for each registered key.
- Numerical parity tests use seeded synthetic checkpoints, strict weight loading and comparisons of full-sequence, prefill and next-token logits. Additional cases exercise quantized weights, batched caches, expert routing, checkpoint transformation and pipeline splits.
- A vision-language model name usually selects its text decoder. The supported inputs depend on the individual model. For example, Muse Spark has a vision encoder and tests that combine image patches with text. Its Python reference uses upstream test formulas for the Metal-only kernels on CPU.
- Registry and fixture coverage do not establish accuracy, memory needs or throughput for full-size production checkpoints. Validate the target checkpoint and hardware before deploying. Distributed tests include single-rank execution and simulated split layouts.

## Architecture keys

Look up the exact case-sensitive `model_type` in `config.json`. Use `MlxLm::Models.get_classes(config)` to resolve it without loading weights.

| Initial | Registered keys |
| --- | --- |
| A | `afm7`, `afmoe`, `apertus` |
| B | `baichuan_m1`, `bailing_hybrid`, `bailing_moe`, `bailing_moe_linear`, `bailing_moe_v3`, `bitnet` |
| C | `cohere`, `cohere2` |
| D | `dbrx`, `deepseek`, `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek_v41`, `dots1` |
| E | `ernie4_5`, `ernie4_5_moe`, `exaone`, `exaone4`, `exaone_moe` |
| F | `falcon_h1` |
| G | `gear`, `gemma`, `gemma2`, `gemma3`, `gemma3_text`, `gemma3n`, `gemma4`, `gemma4_text`, `glm`, `glm4`, `glm4_moe`, `glm4_moe_lite`, `glm_moe_dsa`, `gpt2`, `gpt_bigcode`, `gpt_neox`, `gpt_oss`, `gptj`, `granite`, `granitemoe`, `granitemoehybrid` |
| H | `helium`, `hunyuan`, `hunyuan_v1_dense` |
| I | `internlm2`, `internlm3`, `iquestloopcoder` |
| J | `jamba` |
| K | `Klear`, `kimi_k25`, `kimi_k3`, `kimi_linear`, `kimi_vl` |
| L | `laguna`, `lfm2`, `lfm2-vl`, `lfm2_moe`, `lille-130m`, `llama`, `llama4`, `llama4_text`, `longcat_flash`, `longcat_flash_ngram` |
| M | `mamba`, `mamba2`, `mellum`, `mimo`, `mimo_v2_flash`, `minicpm`, `minicpm3`, `minimax`, `minimax_m3_vl`, `ministral3`, `mistral3`, `mistral4`, `mixtral`, `muse_glimmer`, `muse_spark` |
| N | `nanbeige`, `nanochat`, `nemotron`, `nemotron-nas`, `nemotron_h` |
| O | `olmo`, `olmo2`, `olmo3`, `olmo_hybrid`, `olmoe`, `openelm` |
| P | `phi`, `phi3`, `phi3small`, `phimoe`, `phixtral`, `pixtral`, `plamo`, `plamo2`, `plamo3`, `prism_hadamard_qwen35` |
| Q | `qwen`, `qwen2`, `qwen2_moe`, `qwen2_vl`, `qwen3`, `qwen3_5`, `qwen3_5_moe`, `qwen3_moe`, `qwen3_next`, `qwen3_vl`, `qwen3_vl_moe` |
| R | `recurrent_gemma`, `rwkv7` |
| S | `seed_oss`, `smollm3`, `solar_open`, `spark2_5`, `stablelm`, `starcoder2`, `step3p5` |
| T | `talkie`, `telechat3` |
| Y | `youtu_llm` |

## Configuration aliases

| Incoming `model_type` | Ruby implementation |
| --- | --- |
| `deepseek_v41_text` | `deepseek_v41` |
| `falcon_mamba` | `mamba` |
| `gemma4_unified` | `gemma4` |
| `iquestcoder` | `llama` |
| `joyai_llm_flash` | `deepseek_v3` |
| `kimi_k2` | `deepseek_v3` |
| `llava` | `mistral3` |
| `minimax_m2` | `minimax` |
| `mistral` | `llama` |
| `phi-msft` | `phixtral` |
| `qwen2_5_vl` | `qwen2_vl` |
| `xverse` | `llama` |

A `bailing_hybrid` configuration listing `BailingMoeV3ForCausalLM` under `architectures` selects `bailing_moe_v3`. Other `bailing_hybrid` configurations retain the hybrid implementation. An unknown type raises `ArgumentError`. The loader uses locally registered classes and never executes architecture code supplied by a checkpoint.

See [loading and tokenization](loading-tokenization.md) for strict checkpoint validation, [model internals](model-internals.md) for architecture changes and [the changelog](../CHANGELOG.md) for older Ruby checkpoint names.
