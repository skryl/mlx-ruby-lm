# Troubleshooting mlx-ruby-lm 0.33.0.1

[Documentation index](index.md) · [Installation](installation.md) · [Model selection](models.md#choose-a-checkpoint)

Start with [the runtime check](installation.md#verify-the-runtime). It loads the Ruby binding and sums five numbers without touching a checkpoint. If that works, try [a short raw completion](index.md#generate-your-first-completion) before adding a template, adapter, saved cache or server.

## Ruby 4.1 native build errors

If installing `tokenizers` or `safetensors` fails with `rb_matchext_struct`, `rb_data_type_t` or `handle_weak_references`, the Rust bindings in an older source archive may be incompatible with Ruby 4.1. Follow [the native setup instructions](installation.md#native-gems-on-ruby-41) to select the packaged Cargo helper. In the shell that will run Bundler, check the following.

```bash
ruby --version
bundle --version
printf 'Cargo helper = %s\n' "$CARGO"
"$CARGO" --version
bundle config get force_ruby_platform
```

The helper path should be absolute and end in `script/cargo-ruby41`. The version command should reach Cargo, and Bundler's `force_ruby_platform` setting should be true. Also export `RB_SYS_STABLE_API_COMPILED_FALLBACK=1` in this shell. Retry `bundle install` after correcting the environment.

- If the build cannot find `libclang`, install `libclang-dev` on Ubuntu. On macOS select a full Xcode installation and set `LIBCLANG_PATH` as shown in [installation](installation.md#native-gems-on-ruby-41).
- An error mentioning `Pathname::SEPARATOR_PAT` can come from an old Bundler. Use `gem install bundler -v 4.1.4` followed by `bundle _4.1.4_ install` with Ruby 4.1.
- `safetensors` is a development dependency. The installed library uses native MLX to read model weights.

## Loading the Ruby library

| Symptom | What to do |
| --- | --- |
| `cannot load such file -- mlx` or `mlx_lm` | Run from the directory containing your Gemfile. Use `bundle exec ruby` and put `require "mlx_lm"` inside the script. On Ruby 4.1 a command-line `-rmlx` may run before Bundler sets up the Git dependency. |
| `MLX native extension unavailable` | Check the compiler and platform dependencies in [installation](installation.md#requirements). To see the loader error directly, run the command below with the same Ruby and bundle used by your application. |
| The CLI reports Python errors or different options | A Python virtual environment may also supply `mlx_lm`. In a checkout, use `bundle exec ruby exe/mlx_lm --version`. For an installed gem, use `bundle exec mlx_lm --version` from the application. |
| MLX runs on CPU after requesting a GPU | Set `MLX_DEFAULT_DEVICE=gpu` before requiring the gem. Run the [device check](installation.md#select-a-device) to require a visible GPU. A CPU-only build or a machine without an accessible GPU can fall back to CPU. |

To expose a native loader error, use the binding's local extension when present and the RubyGems extension path otherwise.

```bash
bundle exec ruby -e '
  require "rbconfig"
  spec = Gem.loaded_specs.fetch("mlx")
  extension = RbConfig::CONFIG.fetch("DLEXT")
  local = File.join(spec.full_gem_path, "ext/mlx/native.#{extension}")
  require(File.file?(local) ? local : "mlx/native")
'
```

## Checkpoint errors

| Message or symptom | What to check |
| --- | --- |
| `No cached snapshot` | Confirm the repository ID, exact revision and cache location. Use [an explicit download](loading-tokenization.md#use-a-hugging-face-snapshot) once or point the loader at a local directory. |
| `Model downloads need the optional Hugging Face 'hf' command` | Install the [optional tools](installation.md#optional-tools). For a gated repository, confirm access and authenticate with the Hugging Face CLI. |
| Missing `model_type` or architecture absent from the registry | Inspect the top-level `config.json` and [resolve the architecture](models.md#choose-a-checkpoint). An adapter directory is separate from the base model. Pass it with `adapter_path:` or `--adapter-path`. |
| `No safetensors found`, missing shard or duplicate parameter | Check [the index and shard names](loading-tokenization.md#read-a-checkpoint). Without an index, all matching weight files are read. Use a clean directory containing one revision and one set of weights. |
| `Tokenizer not found` | Supply `tokenizer.json` from the same checkpoint. A standalone `tokenizer.model` cannot satisfy this loader. For weights only, call `MlxLm::LoadUtils.load_model`. |
| Missing keys, extra keys or shape mismatch | Check the architecture, quantization settings and adapter's base revision. Older wrapper-specific Ruby keys may require [migration](../CHANGELOG.md#migration). Keep strict loading enabled for inference. |

## Unexpected output or memory use

| Symptom | What to do |
| --- | --- |
| Chat fails but plain text works | Inspect `tokenizer.apply_chat_template(messages, tokenize: false)`. General Jinja templates use `python3 -I`, which ignores the Python user site. Activate the virtual environment containing Jinja2 before starting Ruby, or [provide a Ruby formatter](loading-tokenization.md#tokenization-and-templates). |
| Replies contain duplicated role markers | Pass the template's token IDs directly to `MlxLm.generate`. For an already formatted CLI prompt, use `--ignore-chat-template`. |
| Generation stops early | Check the final streamed response's `finish_reason`. A value of `length` indicates the token limit. For `stop`, inspect `tokenizer.eos_token_ids`, `generation_config.json` and your stop strings. |
| A cached reply differs unexpectedly | Regenerate the [prompt cache](cache.md) with the same weights, tokenizer, adapter and template. Pass only the suffix after the cached prefix. Generation updates the supplied cache. |
| Memory grows with long inputs | Try a smaller prompt or batch. Lower `--prefill-step-size` to process fewer input tokens at once. `--max-kv-size` bounds eligible attention caches and can change how much context the model retains. For the weights themselves, choose a [smaller or quantized checkpoint](quantization.md). |
