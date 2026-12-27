# Model coverage

[Documentation index](index.md)

Version 0.33.0.1 has **130 architecture keys and 13 configuration aliases**. It covers all 126 architectures and 12 aliases from [Python MLX LM v0.32.2](https://github.com/ml-explore/mlx-lm/tree/v0.32.2), plus Apertus 1.5, Flint, LFM3, Qwen4 Exp and the Apertus text alias from [MLX LM at bd0c171](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5). The Ruby binding and Python MLX LM have separate version numbers.

[Choose a checkpoint](#choose-a-checkpoint) · [Published checkpoints](#published-checkpoints) · [Test scope](#what-the-tests-cover) · [Architecture keys](#architecture-keys) · [Aliases](#configuration-aliases)

## Choose a checkpoint

A checkpoint supplies the trained weights, configuration and tokenizer. The architecture key in `config.json` tells the loader which Ruby implementation to use. Many checkpoints can share one architecture.

| Goal | What to look for |
| --- | --- |
| Try a small model locally | Start with the [4-bit SmolLM example](index.md#generate-your-first-completion). It uses a 135M-parameter model and a short prompt. |
| Complete text | Use a base model with a plain string. In the CLI, `--ignore-chat-template` keeps the prompt as entered. |
| Converse or follow instructions | Pick an instruction-tuned checkpoint and keep its tokenizer and [chat template](loading-tokenization.md#tokenization-and-templates) from the same revision. |
| Fit within a memory budget | Consider [pre-quantized weights](quantization.md#formats). Leave space for intermediate arrays and the [prompt cache](cache.md), which can grow with context length and batch size. |
| Use images or other modalities | Check the specific implementation's input arguments. Many vision-language keys expose the text decoder only. The text CLI accepts text prompts. |

To check the architecture before allocating weights, read the local configuration. For a large model you can download just `config.json` for this step.

```ruby
require "mlx_lm"

config = MlxLm::LoadUtils.load_config("./model")
model_class, args_class = MlxLm::Models.get_classes(config)
p [config.fetch("model_type"), model_class.name, args_class.name]
```

Use the original `model_type` when looking up [aliases](#configuration-aliases). Class resolution alone cannot verify the weights. Once you have the [complete checkpoint](loading-tokenization.md#read-a-checkpoint), load it with the default strict checks.

```ruby
require "mlx_lm"

model, tokenizer = MlxLm.load("./model")
puts MlxLm.generate(model, tokenizer, "Once upon a time", max_tokens: 48)
```

## Published checkpoints

These three Hugging Face revisions were compared on CPU using the installed `mlx-ruby-lm` 0.33.0 gem and Python MLX LM 0.32.2, both with MLX 0.33.0. Each link opens the exact revision used.

| Checkpoint | Revision |
| --- | --- |
| [mlx-community/SmolLM-135M-Instruct-4bit](https://huggingface.co/mlx-community/SmolLM-135M-Instruct-4bit/tree/642e06afe3fab57fd6cc518637c471af0a569e1e) | `642e06afe3fab57fd6cc518637c471af0a569e1e` |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| [mlx-community/Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) | `73e3e38d981303bc594367cd910ea6eb48349da8` |

- With the plain prompt `The capital of France is`, every logit during prompt processing and the first cached decoding step matched exactly. Ruby and Python produced the same 12 greedy token IDs and decoded text.
- For the user message `What is the capital of France?`, both implementations rendered the same template text and token IDs with `enable_thinking: false`. The decoded replies matched with a 12-token limit.

These comparisons cover the listed revisions, inputs and CPU device. A different model revision, prompt, precision or device can change the result. To repeat the examples, use the [first completion and chat walkthrough](index.md#generate-your-first-completion) with the repository and revision from the same row.

## What the tests cover

- The [parity inventory](../test/reports/python_ruby_parity_inventory_snapshot.json) links each of the 130 registered keys to a miniature configuration and a numerical test. The [ONNX report](../test/reports/onnx_compat_full_report.md) records export coverage for these small configurations. An [optional runtime check](model-internals.md#compare-onnx-runtime-with-ruby) compares CPU logits with graph optimizations disabled and enabled.
- Numerical parity tests use seeded synthetic checkpoints, strict weight loading and comparisons of full-sequence, prefill and next-token logits. Additional cases exercise quantized weights, batched caches, expert routing, checkpoint transformation and pipeline splits.
- A vision-language model name usually selects its text decoder. The supported inputs depend on the individual model. For example, Muse Spark has a vision encoder and tests that combine image patches with text. Its Python reference uses upstream test formulas for the Metal-only kernels on CPU.
- The OLMo reference uses token-by-token Python evaluation to avoid a mask error in v0.32.2. BitNet uses the Python Metal operation where available and a CPU unpacking and matrix multiplication reference otherwise. Qwen4 Exp uses indexed gathers and scaled dot-product attention for sparse prefill.
- Registry and fixture coverage do not establish accuracy, memory needs or throughput for full-size production checkpoints. Validate the target checkpoint and hardware before deploying. Distributed tests include single-rank execution and simulated split layouts.

## Models added after the Python release

| Model | Behavior covered by the fixtures |
| --- | --- |
| Apertus 1.5 | The text decoder accepts image and audio token IDs and emits only the configured text vocabulary. The loader drops the separate vision and audio tokenizers. |
| Flint | Full and sliding attention, per-head attention sinks, shared and routed experts, and packed 4-bit weights with 8-bit embeddings. |
| LFM3 | Gated attention, convolutional state and rotating caches for sliding attention. |
| Qwen4 Exp | Compressed sparse attention, recurrent layers and n-gram embeddings. |

The same upstream revision provides [12 additional checkpoint variants](../test/fixtures/main_models/variants) for existing architecture keys.

- Mistral defaults and tied embeddings, plus Mistral Medium FP8 projections in raw and converted form.
- GLM 5.2 shared attention indexers, MiniMax M3.1 NVFP4 weights, PLaMo3 instruction-model YaRN scaling and ERNIE 4.5 MoE routing bias.
- Optional rotary scaling in Cohere, Gemma, Mixtral, Phi, StableLM and StarCoder2.

The [fixture generator](../test/fixtures/main_models/generate.py) records fixed inputs, weights and Python logits. The Ruby tests check full sequences and cached prefill, continuation and single-token decoding after restoring a saved prompt cache. See [model internals](model-internals.md) for the reproduction command.

## Architecture keys

The table uses the canonical `model_type` spelling. `MlxLm::Models.get_classes(config)` also accepts case variants and treats hyphens and underscores as equivalent. It resolves the model and argument classes without loading weights.

| Initial | Registered keys |
| --- | --- |
| A | `afm7`, `afmoe`, `apertus`, `apertus1p5` |
| B | `baichuan_m1`, `bailing_hybrid`, `bailing_moe`, `bailing_moe_linear`, `bailing_moe_v3`, `bitnet` |
| C | `cohere`, `cohere2` |
| D | `dbrx`, `deepseek`, `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `deepseek_v41`, `dots1` |
| E | `ernie4_5`, `ernie4_5_moe`, `exaone`, `exaone4`, `exaone_moe` |
| F | `falcon_h1`, `flint` |
| G | `gear`, `gemma`, `gemma2`, `gemma3`, `gemma3_text`, `gemma3n`, `gemma4`, `gemma4_text`, `glm`, `glm4`, `glm4_moe`, `glm4_moe_lite`, `glm_moe_dsa`, `gpt2`, `gpt_bigcode`, `gpt_neox`, `gpt_oss`, `gptj`, `granite`, `granitemoe`, `granitemoehybrid` |
| H | `helium`, `hunyuan`, `hunyuan_v1_dense` |
| I | `internlm2`, `internlm3`, `iquestloopcoder` |
| J | `jamba` |
| K | `Klear`, `kimi_k25`, `kimi_k3`, `kimi_linear`, `kimi_vl` |
| L | `laguna`, `lfm2`, `lfm2-vl`, `lfm2_moe`, `lfm3`, `lille-130m`, `llama`, `llama4`, `llama4_text`, `longcat_flash`, `longcat_flash_ngram` |
| M | `mamba`, `mamba2`, `mellum`, `mimo`, `mimo_v2_flash`, `minicpm`, `minicpm3`, `minimax`, `minimax_m3_vl`, `ministral3`, `mistral3`, `mistral4`, `mixtral`, `muse_glimmer`, `muse_spark` |
| N | `nanbeige`, `nanochat`, `nemotron`, `nemotron-nas`, `nemotron_h` |
| O | `olmo`, `olmo2`, `olmo3`, `olmo_hybrid`, `olmoe`, `openelm` |
| P | `phi`, `phi3`, `phi3small`, `phimoe`, `phixtral`, `pixtral`, `plamo`, `plamo2`, `plamo3`, `prism_hadamard_qwen35` |
| Q | `qwen`, `qwen2`, `qwen2_moe`, `qwen2_vl`, `qwen3`, `qwen3_5`, `qwen3_5_moe`, `qwen3_moe`, `qwen3_next`, `qwen3_vl`, `qwen3_vl_moe`, `qwen4_exp` |
| R | `recurrent_gemma`, `rwkv7` |
| S | `seed_oss`, `smollm3`, `solar_open`, `spark2_5`, `stablelm`, `starcoder2`, `step3p5` |
| T | `talkie`, `telechat3` |
| Y | `youtu_llm` |

## Configuration aliases

| Incoming `model_type` | Ruby implementation |
| --- | --- |
| `apertus1p5_text` | `apertus` |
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
