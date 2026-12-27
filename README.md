# mlx-ruby-lm

[![Tests](https://github.com/skryl/mlx-ruby-lm/actions/workflows/ci.yml/badge.svg)](https://github.com/skryl/mlx-ruby-lm/actions/workflows/ci.yml) [![Gem Version](https://badge.fury.io/rb/mlx-ruby-lm.svg)](https://rubygems.org/gems/mlx-ruby-lm)

Load a language model from a local checkpoint, generate and stream text, fine-tune adapters and serve OpenAI-style requests in Ruby.

See [model coverage](docs/models.md) for supported architectures and checkpoint formats, or [compare Ruby and Python performance](#performance).

## Installation

Use Ruby 3.4 or newer. On Ruby 4.1, [prepare the Rust extensions](docs/installation.md#native-gems-on-ruby-41) first. Run `gem install mlx-ruby-lm` or add the following line to your Gemfile and run `bundle install`.

```ruby
gem "mlx-ruby-lm"
```

The gem installs a compatible MLX Ruby runtime automatically. A [development checkout](docs/installation.md#develop-and-test) pins the MLX Ruby source revision.

The MLX extension builds native code. Read the [installation guide](docs/installation.md) for build prerequisites, GPU selection and the optional Python dependencies. Ruby loads local safetensors and `tokenizer.json` directly. A cached Hugging Face repository ID works offline. Use `download: true` to invoke the optional `hf` command.

## Generate text

```ruby
require "mlx_lm"

model, tokenizer = MlxLm.load("/path/to/model")
puts MlxLm.generate(model, tokenizer, "The morning train", max_tokens: 64)

messages = [{role: "user", content: "Explain the water cycle in two sentences."}]
prompt = tokenizer.apply_chat_template(messages)
MlxLm.stream_generate(model, tokenizer, prompt, max_tokens: 96).each do |part|
  print part.text
end
puts
```

For multiple inputs, `MlxLm.batch_generate(model, tokenizer, prompts)` returns strings in input order. Pass `return_stats: true` or `return_prompt_caches: true` for a structured response.

## Use the command line

```bash
bundle exec mlx_lm generate --model /path/to/model --prompt "Hello" --max-tokens 64
bundle exec mlx_lm chat --model /path/to/model --system-prompt "Keep replies brief."
bundle exec mlx_lm server --model /path/to/model --host 127.0.0.1 --port 8080
bundle exec mlx_lm convert --model /path/to/model --mlx-path ./packed --quantize --q-bits 4
```

Run `bundle exec mlx_lm --help` to list the commands. In a source checkout, use `bundle exec ruby exe/mlx_lm` to avoid a name collision with the Python CLI. The [CLI guide](docs/cli.md) also covers local fine-tuning, cached prompts, benchmarks and perplexity.

## Performance

On warm, fixed-shape forward passes across all 130 text architectures, Ruby ran at **1.726× Python’s speed on Linux CPU** and **1.136× on macOS Metal**. The suite uses small, seeded models. The generation benchmark uses three [trained checkpoints](#trained-checkpoints).

The **optimized** columns measure the [source commits](#how-to-reproduce-the-comparison) for the 0.33.0.1 gems before the version bump. The **baseline** uses the 0.33.0 gems. Each entry is the geometric mean of Ruby’s speed relative to Python’s, with equal weight per model. **Above 1× favors Ruby.** See [startup costs](#startup-and-repeated-calls) and the [individual results](#all-130-architectures) for details.

| Workload | Optimized CPU | Optimized Metal | Baseline CPU | Baseline Metal |
| --- | ---: | ---: | ---: | ---: |
| Warm, four forwards per evaluation | 1.726× | 1.136× | 0.682× | 0.483× |
| Warm, wait after each forward | 1.711× | 1.081× | 0.674× | 0.597× |
| All 268 forwards including setup | 2.122× | 1.177× | 0.685× | 0.513× |
| Trained models, prompt processing | 11.079× | 0.816× | 1.000× | 0.825× |
| Trained models, greedy decoding | 5.379× | 1.056× | 0.998× | 0.578× |

For each device, both Ruby builds ran against Python on the same GitHub Actions runner. The baseline uses [mlx 0.33.0](https://rubygems.org/gems/mlx/versions/0.33.0) and [mlx-ruby-lm 0.33.0](https://rubygems.org/gems/mlx-ruby-lm/versions/0.33.0) from RubyGems. Hardware, model size and context length can change the results.

### Trained checkpoints

For each model, both languages start with the same 128 input IDs and an empty cache. Prompt throughput is 128 divided by the time in seconds to the first token, including the initial lookahead. Decode speed covers the next 32 tokens. Timing ends at the last emitted token, before the final synchronization. All 33 token IDs matched on every paired request on each device.

Switching from CPU to Metal changed the generated sequence for SmolLM2 and Qwen3 in both languages.

The table shows median tokens per second across six requests per runtime after two warmups. The times exclude loading, tokenization and text formatting.

| Device | Model | Ruby prompt | Python prompt | Prompt ratio | Ruby decode | Python decode | Decode ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | [SmolLM](https://huggingface.co/mlx-community/SmolLM-135M-Instruct-4bit/tree/642e06afe3fab57fd6cc518637c471af0a569e1e) | 58.06 | 1.82 | 31.851× | 15.27 | 1.38 | 11.079× |
| CPU | [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | 64.45 | 20.08 | 3.211× | 21.49 | 7.31 | 2.938× |
| CPU | [Qwen3](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) | 19.27 | 1.45 | 13.299× | 4.94 | 1.03 | 4.782× |
| Metal | [SmolLM](https://huggingface.co/mlx-community/SmolLM-135M-Instruct-4bit/tree/642e06afe3fab57fd6cc518637c471af0a569e1e) | 1,146.51 | 1,324.95 | 0.865× | 164.32 | 117.39 | 1.400× |
| Metal | [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | 786.00 | 1,092.36 | 0.720× | 78.88 | 88.70 | 0.889× |
| Metal | [Qwen3](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) | 620.85 | 710.45 | 0.874× | 87.23 | 92.24 | 0.946× |

SmolLM and SmolLM2 are 135M-parameter instruction models in 4-bit and BF16 precision, respectively. Qwen3 uses the 0.6B 4-bit checkpoint. On Linux CPU, the three-model geometric means were **11.079×** for prompt processing and **5.379×** for decoding. On macOS Metal, the three-model geometric means were **0.816×** for prompt processing and **1.056×** for decoding.

On the Linux x86-64 runner, the Ruby binding used specialized 4-bit and 16-bit projection kernels. The largest gains came from the two 4-bit models. On the hosted Mac, Ruby processed prompts more slowly on all three models. Faster decoding on SmolLM lifted the Metal average above 1×, while SmolLM2 and Qwen3 decoded more slowly than Python.

<details>
<summary>Time to first token and baseline generation ratios</summary>

| Device | Model | Ruby ms | Python ms | Baseline prompt ratio | Baseline decode ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | SmolLM | 2,204.66 | 70,220.52 | 1.000× | 0.999× |
| CPU | SmolLM2 | 1,985.95 | 6,376.01 | 1.002× | 0.998× |
| CPU | Qwen3 | 6,642.53 | 88,341.66 | 0.998× | 0.997× |
| Metal | SmolLM | 111.79 | 96.61 | 0.849× | 0.470× |
| Metal | SmolLM2 | 167.18 | 117.97 | 0.778× | 0.644× |
| Metal | Qwen3 | 206.17 | 180.22 | 0.850× | 0.637× |

</details>

### Startup and repeated calls

The initial group covers four forward passes and can include graph preparation and kernel compilation. It excludes process startup and model loading. Both workers stay alive across architectures. Times are in milliseconds. The 95th percentile (p95) is the 124th shortest time across the 130 models. It shows how long the initial group can take when a model needs more preparation.

| Device | Runtime | First 4 median | First 4 p95 | Next 8 median | Steady median per call |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | Ruby | 7.90 | 24.18 | 8.28 | 0.965 |
| CPU | Python | 7.96 | 1,598.89 | 14.44 | 1.663 |
| Metal | Ruby | 33.10 | 1,014.28 | 9.49 | 0.924 |
| Metal | Python | 29.86 | 1,118.62 | 10.09 | 1.092 |

Including setup, warmup and all 256 timed forwards, the 268-call speed ratios were **2.122× on CPU** and **1.177× on Metal**. We summed the elapsed times for each runtime per model, then took the geometric mean of the 130 ratios.

These results use the default settings. On Metal, `MLX_LM_FUSE_INFERENCE=1` enables [whole-model fusion](docs/architecture-benchmarks.md#setup-and-memory) for repeated stateless inference. It can increase the cost of the first few calls.

### All 130 architectures

| Device | Evaluation | Geometric mean | 95% interval | Arithmetic mean | Median | Ratio ≥ 1× |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | Grouped | 1.726× | 1.707–1.730 | 1.769× | 1.734× | 130/130 |
| CPU | Synchronized | 1.711× | 1.696–1.722 | 1.748× | 1.709× | 130/130 |
| Metal | Grouped | 1.136× | 1.121–1.148 | 1.155× | 1.144× | 112/130 |
| Metal | Synchronized | 1.081× | 1.071–1.093 | 1.092× | 1.079× | 112/130 |

The 95% bootstrap intervals reflect variation across the paired rounds on each runner. The last column counts models with an unrounded median ratio of at least 1×. The family breakdown uses the grouped workload.

| Architecture family | Models | CPU ratio | Metal ratio |
| --- | ---: | ---: | ---: |
| Attention | 63 | 1.775× | 1.122× |
| Attention with experts | 42 | 1.807× | 1.197× |
| Recurrent or hybrid | 13 | 1.571× | 1.078× |
| Recurrent or hybrid with experts | 12 | 1.411× | 1.069× |

Each model runs eight paired rounds of 32 forward passes per runtime with identical weights and token IDs. Ruby and Python alternate who runs first. The warm and synchronized ratios use the median of the eight paired Python times divided by their respective Ruby times. They can differ from the ratio of the displayed medians.

Ruby and Python times are independent medians in milliseconds per forward. **Warm** and **Baseline** evaluate four forwards together. **Sync** waits after each forward. **All 268** includes setup and warmup in the grouped workload.

<details>
<summary>Linux CPU · all 130 models</summary>

| Architecture | Ruby ms | Python ms | Warm | Sync | All 268 | Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `afm7` | 1.457 | 2.599 | 1.782× | 1.735× | 4.223× | 0.730× |
| `afmoe` | 0.896 | 1.679 | 1.876× | 1.887× | 1.820× | 0.673× |
| `apertus` | 0.792 | 1.509 | 1.919× | 1.831× | 4.528× | 0.680× |
| `apertus1p5` | 1.104 | 1.451 | 1.341× | 1.329× | 1.296× | 0.647× |
| `baichuan_m1` | 0.855 | 1.572 | 2.165× | 2.200× | 2.020× | 0.695× |
| `bailing_hybrid` | 1.182 | 2.442 | 1.942× | 1.813× | 1.907× | 0.653× |
| `bailing_moe` | 0.714 | 1.624 | 2.222× | 2.159× | 7.487× | 0.687× |
| `bailing_moe_linear` | 2.507 | 4.497 | 1.797× | 1.800× | 1.721× | 0.663× |
| `bailing_moe_v3` | 1.830 | 2.389 | 1.308× | 1.322× | 6.795× | 0.667× |
| `bitnet` | 1.369 | 2.381 | 1.747× | 2.100× | 3.186× | 0.440× |
| `cohere` | 0.806 | 1.286 | 1.582× | 1.487× | 1.522× | 0.772× |
| `cohere2` | 0.840 | 1.044 | 1.247× | 1.353× | 1.160× | 0.727× |
| `dbrx` | 1.137 | 3.502 | 3.065× | 2.969× | 3.057× | 1.161× |
| `deepseek` | 0.699 | 1.389 | 1.988× | 1.901× | 1.883× | 0.700× |
| `deepseek_v2` | 1.215 | 1.765 | 1.435× | 1.457× | 1.394× | 0.663× |
| `deepseek_v3` | 1.114 | 2.209 | 1.961× | 1.654× | 5.661× | 0.661× |
| `deepseek_v32` | 1.765 | 3.081 | 1.721× | 1.703× | 1.545× | 0.701× |
| `deepseek_v41` | 13.807 | 20.129 | 1.468× | 1.497× | 1.563× | 0.646× |
| `dots1` | 0.886 | 1.798 | 2.017× | 2.041× | 4.099× | 0.680× |
| `ernie4_5` | 0.777 | 1.339 | 1.754× | 1.612× | 1.641× | 0.810× |
| `ernie4_5_moe` | 0.897 | 1.569 | 1.774× | 1.770× | 1.763× | 0.640× |
| `exaone` | 0.687 | 1.264 | 1.841× | 1.819× | 1.830× | 0.755× |
| `exaone4` | 0.747 | 1.414 | 1.907× | 1.739× | 1.875× | 0.761× |
| `exaone_moe` | 0.781 | 1.454 | 1.859× | 1.596× | 6.736× | 0.660× |
| `falcon_h1` | 2.093 | 3.416 | 1.610× | 1.622× | 3.526× | 0.617× |
| `flint` | 0.885 | 1.514 | 1.838× | 2.225× | 1.667× | 0.666× |
| `gear` | 1.742 | 2.685 | 1.542× | 1.565× | 4.839× | 0.648× |
| `gemma` | 0.795 | 1.319 | 1.649× | 1.511× | 3.920× | 0.674× |
| `gemma2` | 0.953 | 1.540 | 1.619× | 1.738× | 1.614× | 0.618× |
| `gemma3` | 1.143 | 1.806 | 1.595× | 1.868× | 3.261× | 0.645× |
| `gemma3_text` | 1.132 | 1.811 | 1.593× | 1.385× | 1.586× | 0.644× |
| `gemma3n` | 3.835 | 6.784 | 1.777× | 1.635× | 3.807× | 0.638× |
| `gemma4` | 1.660 | 2.625 | 1.566× | 1.742× | 4.842× | 0.643× |
| `gemma4_text` | 2.325 | 3.656 | 1.583× | 1.670× | 1.512× | 0.614× |
| `glm` | 0.775 | 1.310 | 1.673× | 1.442× | 1.625× | 0.711× |
| `glm4` | 0.849 | 1.490 | 1.749× | 1.694× | 1.719× | 0.739× |
| `glm4_moe` | 1.211 | 1.793 | 1.486× | 1.760× | 1.398× | 0.709× |
| `glm4_moe_lite` | 1.119 | 1.809 | 1.603× | 1.873× | 3.142× | 0.658× |
| `glm_moe_dsa` | 1.737 | 2.951 | 1.697× | 1.722× | 1.614× | 0.705× |
| `gpt2` | 1.005 | 1.227 | 1.211× | 1.180× | 1.199× | 0.695× |
| `gpt_bigcode` | 0.774 | 0.996 | 1.290× | 1.220× | 1.259× | 0.694× |
| `gpt_neox` | 1.048 | 1.521 | 1.453× | 1.428× | 1.460× | 0.705× |
| `gpt_oss` | 0.885 | 1.705 | 1.934× | 1.760× | 4.183× | 0.659× |
| `gptj` | 0.990 | 1.431 | 1.450× | 1.553× | 1.370× | 0.734× |
| `granite` | 0.681 | 1.473 | 2.170× | 2.081× | 2.068× | 0.832× |
| `granitemoe` | 0.739 | 1.612 | 2.180× | 2.253× | 2.161× | 0.680× |
| `granitemoehybrid` | 1.162 | 1.656 | 1.476× | 1.705× | 3.352× | 0.533× |
| `helium` | 0.779 | 1.603 | 2.055× | 1.888× | 1.917× | 0.728× |
| `hunyuan` | 1.155 | 1.704 | 1.461× | 1.519× | 1.436× | 0.661× |
| `hunyuan_v1_dense` | 0.908 | 1.432 | 1.568× | 1.795× | 1.547× | 0.758× |
| `internlm2` | 0.754 | 1.418 | 1.863× | 1.870× | 1.738× | 0.711× |
| `internlm3` | 0.841 | 1.451 | 1.749× | 1.646× | 1.763× | 0.693× |
| `iquestloopcoder` | 1.266 | 3.071 | 2.414× | 2.213× | 5.665× | 0.715× |
| `jamba` | 1.252 | 2.000 | 1.612× | 1.550× | 3.253× | 0.284× |
| `kimi_k25` | 1.120 | 1.846 | 1.651× | 1.633× | 1.645× | 0.650× |
| `kimi_k3` | 4.245 | 4.315 | 1.024× | 1.014× | 4.770× | 0.542× |
| `kimi_linear` | 1.745 | 1.994 | 1.140× | 1.138× | 3.521× | 0.608× |
| `kimi_vl` | 1.148 | 1.849 | 1.623× | 1.618× | 1.597× | 0.601× |
| `Klear` | 0.954 | 1.801 | 1.905× | 1.991× | 3.664× | 0.720× |
| `laguna` | 1.022 | 1.904 | 1.854× | 1.821× | 1.774× | 0.687× |
| `lfm2` | 0.563 | 1.063 | 1.890× | 1.889× | 1.861× | 0.715× |
| `lfm2-vl` | 0.561 | 1.060 | 1.890× | 2.381× | 1.863× | 0.708× |
| `lfm2_moe` | 0.661 | 1.218 | 1.858× | 1.590× | 1.596× | 0.672× |
| `lfm3` | 1.190 | 2.203 | 1.850× | 1.825× | 1.845× | 0.725× |
| `lille-130m` | 1.430 | 1.794 | 1.247× | 1.335× | 1.242× | 0.802× |
| `llama` | 0.578 | 1.350 | 2.339× | 2.408× | 2.074× | 0.729× |
| `llama4` | 1.703 | 2.908 | 1.702× | 1.713× | 1.688× | 0.672× |
| `llama4_text` | 0.771 | 1.236 | 1.597× | 1.536× | 1.582× | 0.701× |
| `longcat_flash` | 2.239 | 3.836 | 1.696× | 1.641× | 1.724× | 0.682× |
| `longcat_flash_ngram` | 2.534 | 4.258 | 1.684× | 1.659× | 1.655× | 0.645× |
| `mamba` | 0.905 | 3.495 | 3.863× | 3.737× | 3.594× | 0.622× |
| `mamba2` | 0.674 | 1.009 | 1.529× | 1.418× | 4.418× | 0.602× |
| `mellum` | 0.891 | 1.807 | 2.135× | 2.195× | 1.977× | 0.669× |
| `mimo` | 0.703 | 1.319 | 1.884× | 1.829× | 1.812× | 0.740× |
| `mimo_v2_flash` | 0.964 | 1.799 | 1.891× | 1.662× | 4.077× | 0.634× |
| `minicpm` | 0.543 | 1.520 | 2.729× | 2.305× | 2.650× | 0.729× |
| `minicpm3` | 1.121 | 1.652 | 1.454× | 1.356× | 1.414× | 0.672× |
| `minimax` | 0.996 | 1.798 | 1.793× | 1.813× | 1.647× | 0.721× |
| `minimax_m3_vl` | 1.628 | 2.486 | 1.510× | 1.524× | 1.370× | 0.661× |
| `ministral3` | 0.769 | 1.464 | 1.913× | 2.338× | 1.921× | 0.731× |
| `mistral3` | 1.126 | 1.964 | 1.732× | 1.694× | 1.590× | 0.696× |
| `mistral4` | 1.115 | 1.944 | 1.770× | 1.659× | 1.817× | 0.676× |
| `mixtral` | 0.675 | 1.529 | 2.251× | 2.217× | 2.226× | 0.696× |
| `muse_glimmer` | 1.105 | 1.680 | 1.521× | 1.527× | 1.498× | 0.713× |
| `muse_spark` | 1.544 | 2.350 | 1.517× | 1.535× | 1.411× | 0.685× |
| `nanbeige` | 1.126 | 2.590 | 2.300× | 2.280× | 2.280× | 0.722× |
| `nanochat` | 1.018 | 1.380 | 1.346× | 1.323× | 3.212× | 0.671× |
| `nemotron` | 0.878 | 1.420 | 1.616× | 1.550× | 1.586× | 0.753× |
| `nemotron-nas` | 0.439 | 0.922 | 2.072× | 1.844× | 2.123× | 0.769× |
| `nemotron_h` | 0.930 | 1.290 | 1.389× | 1.401× | 1.375× | 0.513× |
| `olmo` | 0.618 | 1.583 | 2.550× | 1.846× | 2.362× | 0.734× |
| `olmo2` | 0.643 | 1.539 | 2.477× | 2.015× | 2.473× | 0.801× |
| `olmo3` | 1.244 | 2.718 | 2.169× | 2.211× | 2.164× | 0.702× |
| `olmo_hybrid` | 1.790 | 2.075 | 1.164× | 1.278× | 3.428× | 0.684× |
| `olmoe` | 0.775 | 1.749 | 2.287× | 2.163× | 2.249× | 0.695× |
| `openelm` | 0.966 | 1.451 | 1.692× | 1.956× | 1.742× | 0.753× |
| `phi` | 0.833 | 1.321 | 1.596× | 1.533× | 1.532× | 0.659× |
| `phi3` | 0.726 | 1.190 | 1.737× | 1.792× | 1.633× | 0.731× |
| `phi3small` | 8.340 | 8.389 | 1.018× | 1.021× | 1.497× | 0.709× |
| `phimoe` | 1.185 | 2.025 | 1.714× | 1.714× | 1.700× | 0.711× |
| `phixtral` | 0.901 | 1.485 | 1.652× | 1.638× | 1.630× | 0.646× |
| `pixtral` | 0.700 | 1.323 | 1.880× | 1.885× | 1.851× | 0.726× |
| `plamo` | 0.609 | 1.213 | 1.987× | 1.929× | 2.036× | 0.731× |
| `plamo2` | 1.760 | 2.558 | 1.440× | 1.438× | 1.429× | 0.665× |
| `plamo3` | 1.022 | 1.800 | 1.764× | 1.656× | 1.755× | 0.650× |
| `prism_hadamard_qwen35` | 6.009 | 6.426 | 1.070× | 1.046× | 1.072× | 0.871× |
| `qwen` | 0.498 | 1.268 | 2.587× | 2.594× | 2.619× | 0.747× |
| `qwen2` | 0.607 | 1.448 | 2.385× | 2.235× | 2.343× | 0.758× |
| `qwen2_moe` | 1.087 | 1.698 | 1.559× | 1.751× | 1.676× | 0.743× |
| `qwen2_vl` | 0.608 | 1.367 | 2.268× | 1.877× | 2.254× | 0.746× |
| `qwen3` | 0.659 | 1.521 | 2.301× | 2.253× | 2.320× | 0.752× |
| `qwen3_5` | 2.609 | 3.047 | 1.166× | 1.184× | 1.160× | 0.652× |
| `qwen3_5_moe` | 3.232 | 3.737 | 1.156× | 1.219× | 1.118× | 0.637× |
| `qwen3_moe` | 0.735 | 1.669 | 2.299× | 2.192× | 2.190× | 0.680× |
| `qwen3_next` | 3.112 | 3.624 | 1.172× | 1.361× | 1.126× | 0.660× |
| `qwen3_vl` | 0.688 | 1.529 | 2.243× | 1.894× | 2.302× | 0.739× |
| `qwen3_vl_moe` | 0.740 | 1.647 | 2.224× | 2.261× | 2.199× | 0.735× |
| `qwen4_exp` | 3.240 | 4.520 | 1.401× | 1.391× | 2.067× | 0.607× |
| `recurrent_gemma` | 1.642 | 2.281 | 1.389× | 1.456× | 1.384× | 0.547× |
| `rwkv7` | 2.208 | 2.720 | 1.262× | 1.379× | 4.858× | 0.422× |
| `seed_oss` | 0.700 | 1.285 | 1.811× | 1.349× | 1.905× | 0.696× |
| `smollm3` | 0.700 | 1.409 | 1.993× | 1.578× | 1.933× | 0.726× |
| `solar_open` | 0.824 | 1.409 | 1.726× | 1.640× | 4.116× | 0.674× |
| `spark2_5` | 0.806 | 1.548 | 1.944× | 1.851× | 1.945× | 0.713× |
| `stablelm` | 0.911 | 1.433 | 1.571× | 1.470× | 1.560× | 0.710× |
| `starcoder2` | 0.826 | 1.440 | 1.741× | 1.736× | 1.727× | 0.664× |
| `step3p5` | 1.183 | 1.802 | 1.522× | 2.058× | 8.340× | 0.660× |
| `talkie` | 1.166 | 1.555 | 1.344× | 1.338× | 1.323× | 0.716× |
| `telechat3` | 0.697 | 1.260 | 1.811× | 2.126× | 1.737× | 0.842× |
| `youtu_llm` | 1.140 | 1.724 | 1.515× | 1.651× | 1.529× | 0.732× |

</details>

<details>
<summary>macOS Metal · all 130 models</summary>

| Architecture | Ruby ms | Python ms | Warm | Sync | All 268 | Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `afm7` | 1.066 | 1.136 | 1.095× | 1.159× | 1.996× | 0.667× |
| `afmoe` | 0.936 | 1.070 | 1.138× | 1.162× | 1.241× | 0.497× |
| `apertus` | 0.752 | 0.701 | 0.920× | 1.015× | 0.391× | 0.563× |
| `apertus1p5` | 0.622 | 0.510 | 0.880× | 0.973× | 1.013× | 0.480× |
| `baichuan_m1` | 1.096 | 1.295 | 1.183× | 1.137× | 1.165× | 0.567× |
| `bailing_hybrid` | 1.043 | 1.297 | 1.253× | 1.122× | 0.460× | 0.482× |
| `bailing_moe` | 0.844 | 0.939 | 1.166× | 1.148× | 3.491× | 0.626× |
| `bailing_moe_linear` | 1.913 | 2.436 | 1.273× | 1.219× | 1.441× | 0.530× |
| `bailing_moe_v3` | 1.855 | 2.078 | 1.001× | 1.061× | 2.168× | 0.513× |
| `bitnet` | 1.625 | 1.395 | 0.934× | 0.772× | 0.909× | 0.194× |
| `cohere` | 0.800 | 0.958 | 1.247× | 1.064× | 1.454× | 0.620× |
| `cohere2` | 0.783 | 0.814 | 1.197× | 1.138× | 1.051× | 0.557× |
| `dbrx` | 1.834 | 5.753 | 3.232× | 2.512× | 2.985× | 1.608× |
| `deepseek` | 1.199 | 1.342 | 1.170× | 1.155× | 0.510× | 0.486× |
| `deepseek_v2` | 1.899 | 1.819 | 1.063× | 1.324× | 0.917× | 0.518× |
| `deepseek_v3` | 1.104 | 1.098 | 0.977× | 1.017× | 3.161× | 0.571× |
| `deepseek_v32` | 1.453 | 1.685 | 1.163× | 1.130× | 1.057× | 0.455× |
| `deepseek_v41` | 11.612 | 13.941 | 1.164× | 1.047× | 1.186× | 0.538× |
| `dots1` | 1.733 | 1.974 | 1.244× | 1.132× | 1.961× | 0.631× |
| `ernie4_5` | 1.066 | 1.242 | 1.115× | 1.055× | 1.143× | 0.415× |
| `ernie4_5_moe` | 1.311 | 1.326 | 1.029× | 1.180× | 1.031× | 0.510× |
| `exaone` | 0.634 | 0.791 | 1.258× | 1.099× | 1.134× | 0.629× |
| `exaone4` | 0.768 | 0.873 | 1.200× | 1.100× | 1.062× | 0.541× |
| `exaone_moe` | 1.020 | 1.044 | 1.076× | 1.047× | 3.186× | 0.391× |
| `falcon_h1` | 1.796 | 2.223 | 1.238× | 1.280× | 1.737× | 0.479× |
| `flint` | 0.933 | 1.004 | 1.151× | 1.056× | 0.910× | 0.541× |
| `gear` | 1.790 | 1.853 | 1.014× | 1.029× | 0.772× | 0.524× |
| `gemma` | 1.179 | 1.228 | 1.164× | 1.026× | 0.829× | 0.474× |
| `gemma2` | 1.112 | 1.101 | 0.967× | 1.079× | 0.293× | 0.287× |
| `gemma3` | 1.059 | 0.993 | 1.009× | 0.922× | 1.980× | 0.378× |
| `gemma3_text` | 1.097 | 1.494 | 1.423× | 1.003× | 1.442× | 0.316× |
| `gemma3n` | 5.263 | 5.014 | 1.013× | 1.081× | 1.655× | 0.469× |
| `gemma4` | 1.701 | 1.685 | 1.068× | 1.020× | 3.247× | 0.490× |
| `gemma4_text` | 1.735 | 1.485 | 0.818× | 0.893× | 0.852× | 0.440× |
| `glm` | 0.574 | 0.648 | 1.139× | 0.984× | 1.112× | 0.512× |
| `glm4` | 0.582 | 0.827 | 1.359× | 1.168× | 1.288× | 0.507× |
| `glm4_moe` | 0.964 | 1.046 | 1.114× | 1.065× | 1.009× | 0.451× |
| `glm4_moe_lite` | 0.959 | 1.095 | 1.123× | 1.115× | 2.261× | 0.481× |
| `glm_moe_dsa` | 1.201 | 1.335 | 1.179× | 1.103× | 1.136× | 0.545× |
| `gpt2` | 0.824 | 0.638 | 0.873× | 0.951× | 0.781× | 0.332× |
| `gpt_bigcode` | 0.600 | 0.667 | 1.120× | 1.001× | 1.372× | 0.446× |
| `gpt_neox` | 0.961 | 0.883 | 0.986× | 0.907× | 0.939× | 0.453× |
| `gpt_oss` | 0.820 | 0.875 | 1.218× | 1.146× | 2.374× | 0.419× |
| `gptj` | 0.913 | 1.012 | 1.014× | 1.065× | 1.016× | 0.520× |
| `granite` | 0.834 | 0.976 | 1.168× | 1.111× | 0.455× | 0.589× |
| `granitemoe` | 0.861 | 0.990 | 1.123× | 1.123× | 1.116× | 0.468× |
| `granitemoehybrid` | 0.882 | 1.167 | 1.325× | 1.159× | 2.415× | 0.415× |
| `helium` | 1.122 | 1.090 | 1.067× | 1.009× | 1.111× | 0.406× |
| `hunyuan` | 0.865 | 1.106 | 1.220× | 1.013× | 1.195× | 0.428× |
| `hunyuan_v1_dense` | 0.692 | 0.871 | 1.304× | 0.988× | 1.226× | 0.592× |
| `internlm2` | 0.699 | 0.891 | 1.228× | 1.118× | 1.132× | 0.473× |
| `internlm3` | 0.634 | 0.741 | 1.134× | 1.147× | 1.064× | 0.619× |
| `iquestloopcoder` | 1.478 | 1.717 | 1.148× | 1.097× | 2.440× | 0.519× |
| `jamba` | 1.394 | 1.657 | 1.223× | 1.111× | 1.619× | 0.254× |
| `kimi_k25` | 0.985 | 1.167 | 1.254× | 0.920× | 1.210× | 0.536× |
| `kimi_k3` | 4.396 | 3.573 | 0.780× | 0.820× | 1.393× | 0.357× |
| `kimi_linear` | 1.488 | 1.556 | 0.947× | 1.039× | 2.349× | 0.504× |
| `kimi_vl` | 0.760 | 0.866 | 1.135× | 1.171× | 1.096× | 0.574× |
| `Klear` | 0.980 | 1.152 | 1.168× | 1.185× | 0.928× | 0.635× |
| `laguna` | 1.067 | 1.164 | 1.140× | 1.116× | 0.561× | 0.529× |
| `lfm2` | 0.604 | 0.682 | 1.128× | 1.018× | 1.097× | 0.497× |
| `lfm2-vl` | 0.605 | 0.675 | 1.045× | 1.095× | 1.036× | 0.579× |
| `lfm2_moe` | 0.880 | 0.965 | 1.157× | 1.110× | 1.142× | 0.582× |
| `lfm3` | 0.871 | 0.990 | 1.152× | 1.191× | 1.045× | 0.545× |
| `lille-130m` | 0.582 | 0.732 | 1.217× | 1.193× | 1.124× | 0.368× |
| `llama` | 0.580 | 0.694 | 1.272× | 1.012× | 0.447× | 0.465× |
| `llama4` | 1.347 | 1.737 | 1.258× | 1.106× | 1.109× | 0.384× |
| `llama4_text` | 0.662 | 0.771 | 1.157× | 1.208× | 1.140× | 0.635× |
| `longcat_flash` | 2.035 | 2.307 | 1.098× | 1.148× | 1.106× | 0.530× |
| `longcat_flash_ngram` | 3.159 | 3.621 | 1.176× | 1.261× | 0.992× | 0.590× |
| `mamba` | 0.714 | 1.638 | 2.244× | 2.026× | 2.354× | 0.545× |
| `mamba2` | 0.473 | 0.522 | 1.082× | 1.067× | 3.085× | 0.451× |
| `mellum` | 0.525 | 0.676 | 1.310× | 1.108× | 1.201× | 0.493× |
| `mimo` | 0.461 | 0.493 | 1.047× | 0.991× | 1.004× | 0.339× |
| `mimo_v2_flash` | 0.690 | 0.709 | 1.119× | 1.148× | 2.247× | 0.421× |
| `minicpm` | 0.619 | 0.619 | 1.154× | 1.063× | 0.395× | 0.319× |
| `minicpm3` | 0.760 | 0.942 | 1.172× | 1.126× | 1.100× | 0.468× |
| `minimax` | 0.915 | 1.195 | 1.323× | 1.040× | 1.244× | 0.504× |
| `minimax_m3_vl` | 1.134 | 1.261 | 1.144× | 1.055× | 1.071× | 0.467× |
| `ministral3` | 0.488 | 0.721 | 1.427× | 1.346× | 1.328× | 0.543× |
| `mistral3` | 0.999 | 1.197 | 1.213× | 1.099× | 1.152× | 0.626× |
| `mistral4` | 1.146 | 1.427 | 1.254× | 1.181× | 1.198× | 0.474× |
| `mixtral` | 0.866 | 1.116 | 1.337× | 1.120× | 1.363× | 0.560× |
| `muse_glimmer` | 1.307 | 1.559 | 1.324× | 1.189× | 0.593× | 0.461× |
| `muse_spark` | 1.467 | 1.338 | 0.989× | 0.842× | 2.317× | 0.345× |
| `nanbeige` | 1.144 | 1.307 | 1.139× | 1.054× | 1.104× | 0.437× |
| `nanochat` | 0.768 | 0.879 | 1.117× | 1.092× | 1.291× | 0.271× |
| `nemotron` | 0.630 | 0.799 | 1.250× | 1.138× | 1.217× | 0.583× |
| `nemotron-nas` | 0.520 | 0.548 | 1.033× | 1.114× | 1.078× | 0.508× |
| `nemotron_h` | 1.098 | 1.222 | 1.103× | 1.029× | 1.068× | 0.445× |
| `olmo` | 0.590 | 0.627 | 1.043× | 0.976× | 0.996× | 0.500× |
| `olmo2` | 0.744 | 0.772 | 1.036× | 1.083× | 1.029× | 0.434× |
| `olmo3` | 1.257 | 1.461 | 1.148× | 1.154× | 1.077× | 0.441× |
| `olmo_hybrid` | 1.630 | 1.569 | 0.913× | 1.060× | 0.964× | 0.537× |
| `olmoe` | 1.113 | 1.371 | 1.198× | 1.104× | 1.126× | 0.419× |
| `openelm` | 0.905 | 0.997 | 1.140× | 1.013× | 1.062× | 0.500× |
| `phi` | 1.051 | 1.194 | 1.109× | 1.037× | 1.078× | 0.508× |
| `phi3` | 0.808 | 0.998 | 1.241× | 1.131× | 1.166× | 0.540× |
| `phi3small` | 3.732 | 1.847 | 0.522× | 0.829× | 0.768× | 0.327× |
| `phimoe` | 1.522 | 2.283 | 1.407× | 1.201× | 1.237× | 0.442× |
| `phixtral` | 1.212 | 1.200 | 0.922× | 1.070× | 0.939× | 0.459× |
| `pixtral` | 0.781 | 0.970 | 1.254× | 1.101× | 1.121× | 0.437× |
| `plamo` | 0.739 | 0.903 | 1.220× | 1.016× | 1.042× | 0.528× |
| `plamo2` | 1.748 | 1.766 | 1.029× | 1.082× | 1.017× | 0.409× |
| `plamo3` | 0.801 | 0.840 | 1.044× | 1.167× | 0.943× | 0.475× |
| `prism_hadamard_qwen35` | 3.045 | 2.728 | 0.811× | 0.894× | 0.996× | 0.281× |
| `qwen` | 0.814 | 1.030 | 1.094× | 0.985× | 1.139× | 0.657× |
| `qwen2` | 0.843 | 0.962 | 1.144× | 1.056× | 1.058× | 0.465× |
| `qwen2_moe` | 1.412 | 1.639 | 1.195× | 1.079× | 1.105× | 0.557× |
| `qwen2_vl` | 0.702 | 0.889 | 1.250× | 1.109× | 1.107× | 0.574× |
| `qwen3` | 0.750 | 0.971 | 1.237× | 1.015× | 1.201× | 0.525× |
| `qwen3_5` | 3.002 | 3.052 | 0.994× | 1.025× | 0.978× | 0.562× |
| `qwen3_5_moe` | 3.155 | 3.175 | 1.023× | 1.023× | 1.037× | 0.521× |
| `qwen3_moe` | 0.863 | 1.187 | 1.477× | 1.048× | 1.163× | 0.450× |
| `qwen3_next` | 3.232 | 3.061 | 0.880× | 0.981× | 0.864× | 0.556× |
| `qwen3_vl` | 0.727 | 0.821 | 1.162× | 1.045× | 1.153× | 0.446× |
| `qwen3_vl_moe` | 0.847 | 0.997 | 1.229× | 1.077× | 1.207× | 0.581× |
| `qwen4_exp` | 3.416 | 3.601 | 1.020× | 1.016× | 0.961× | 0.467× |
| `recurrent_gemma` | 1.957 | 2.173 | 1.084× | 1.052× | 0.652× | 0.455× |
| `rwkv7` | 2.210 | 1.814 | 0.786× | 0.755× | 0.801× | 0.403× |
| `seed_oss` | 0.673 | 0.788 | 1.143× | 1.001× | 1.163× | 0.429× |
| `smollm3` | 0.632 | 0.788 | 1.299× | 1.016× | 1.268× | 0.564× |
| `solar_open` | 0.789 | 1.043 | 1.239× | 1.159× | 2.369× | 0.481× |
| `spark2_5` | 0.622 | 0.678 | 1.191× | 1.040× | 1.027× | 0.392× |
| `stablelm` | 0.554 | 0.614 | 1.103× | 1.185× | 1.074× | 0.604× |
| `starcoder2` | 0.589 | 0.694 | 1.161× | 1.198× | 1.092× | 0.605× |
| `step3p5` | 0.876 | 1.174 | 1.139× | 1.031× | 6.305× | 0.421× |
| `talkie` | 0.519 | 0.640 | 1.327× | 1.067× | 1.218× | 0.575× |
| `telechat3` | 0.617 | 0.689 | 1.137× | 1.014× | 1.143× | 0.507× |
| `youtu_llm` | 0.599 | 0.630 | 1.094× | 1.101× | 0.999× | 0.532× |

</details>

### How to reproduce the comparison

The [benchmark guide](docs/architecture-benchmarks.md) includes commands, numerical tolerances and the [checkpoint manifest](benchmark/checkpoints/models.json). Both runtimes used MLX 0.33.0. On Linux they shared the same MLX and BLAS binaries. On macOS the Ruby extension used its source build and Python used the wheel’s Metal library. The Python reference used [mlx-lm 0.32.2](https://github.com/ml-explore/mlx-lm/commit/93e6d4a6447b3080861985947f0820e76fcb957d) for 126 entries and [bd0c171](https://github.com/ml-explore/mlx-lm/commit/bd0c171d51c5791b9640688ae23b915cf3fdf4b5) for `apertus1p5`, `flint`, `lfm3` and `qwen4_exp`.

The architecture suite checks full logits before and after timing. All comparisons passed at absolute tolerance 0.0001, or 0.001 for Prism and Muse Spark. Inputs have batch size one and six tokens, except `olmo`, where both workers use one token due to a Python masking issue. On CPU, BitNet uses reference unpacking and Muse Spark uses the upstream formulas for its Metal kernels. Multimodal models run their text decoder only.

Measured on 2026-12-27 using [LM `748abc52`](https://github.com/skryl/mlx-ruby-lm/commit/748abc52ac70b9934dcbf523ebfc1973c2e183df) and [core `c1a834c4`](https://github.com/skryl/mlx-ruby/commit/c1a834c407b3ed310677cc483186c54bd6d9a771). The [benchmark run](https://github.com/skryl/mlx-ruby-lm/actions/runs/52059653592) used these environments.

- [Linux CPU](https://github.com/skryl/mlx-ruby-lm/actions/runs/52059653592/job/160969503248) on AMD EPYC 7763 64-Core Processor with Ruby 4.0.1 and Python 3.12.16.
- [macOS Metal](https://github.com/skryl/mlx-ruby-lm/actions/runs/52059653592/job/160969503551) on Apple Paravirtual device with Ruby 4.0.1 and Python 3.12.10.

Correctness tests passed on Ruby 3.4, 4.0 and 4.1 for [LM on CPU](https://github.com/skryl/mlx-ruby-lm/actions/runs/52059653575), [LM on Metal](https://github.com/skryl/mlx-ruby-lm/actions/runs/52059653369), [core on CPU](https://github.com/skryl/mlx-ruby/actions/runs/52059613374) and [core on Metal](https://github.com/skryl/mlx-ruby/actions/runs/52059613592).

The [architecture results](docs/benchmarks/architectures.csv) and [checkpoint results](docs/benchmarks/checkpoints.csv) include unrounded timings, memory measurements and revisions. The raw data covers [8,320 paired rounds](docs/benchmarks/architecture-pairs.csv) and [192 generation requests](docs/benchmarks/checkpoint-requests.csv), including warmups and generated token IDs.

## Documentation

- [Installation and tests](docs/installation.md)
- [Ruby API](docs/ruby-apis.md)
- [Models](docs/models.md)
- [Generation and sampling](docs/generation-sampling.md)
- [Server](docs/server.md)
- [All documentation](docs/index.md)
- [Package and release checks](docs/release.md)
- [Release notes](https://github.com/skryl/mlx-ruby-lm/releases)

## License

Distributed under the [MIT license](LICENSE.txt). See the [upstream MLX LM notice](docs/third-party.md).
