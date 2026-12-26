# Loading and tokenization

[Documentation index](index.md)

## Read a checkpoint

Keep the files from a single model revision together. For a typical text model, `./model` should contain the following files.

| Files | Purpose |
| --- | --- |
| `config.json` | Selects the [architecture](models.md#choose-a-checkpoint) and describes its dimensions and weight format. |
| `model.safetensors` or a set of shards | Contains the parameters. When `model.safetensors.index.json` is present, the loader reads every shard named by its `weight_map`. Otherwise it reads all `model*.safetensors` files in the directory. |
| `tokenizer.json` | Required by `MlxLm.load` to encode and decode text. You can load weights alone with `MlxLm::LoadUtils.load_model`. |
| `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json` | Optional metadata for special tokens, prompt formatting and end-of-sequence IDs. Keep these files when the checkpoint supplies them. |

Load the model, tokenizer and resolved configuration together. Omit `return_config: true` when you only need the first two values.

```ruby
require "mlx_lm"

model, tokenizer, config = MlxLm.load("./model", return_config: true)
p [config["model_type"], tokenizer.vocab_size, tokenizer.eos_token_ids.to_a]
```

The loader resolves the architecture, reads tensors with native MLX, applies model-specific weight transformations and creates any quantized modules. Strict loading checks parameter names and shapes. Use `lazy: true` to defer evaluation until the first operation. Reserve `strict: false` for intentional partial loads, where some parameters may retain their initialized values.

- `MlxLm::LoadUtils.load_model(path)` returns `[model, config]`. `MlxLm::LoadUtils.load_tokenizer(path)` creates just the tokenizer. Both take a local directory.
- `model_config:` and `tokenizer_config:` override settings. An `eos_token_id` in `generation_config.json` takes precedence over the value in `config.json`.
- `adapter_path:` applies `adapter_config.json` and `adapters.safetensors`. Invalid adapter keys or shapes raise an error.
- `MlxLm::LoadUtils.sharded_load` accepts tensor and pipeline groups. `pipeline_load` selects the default pipeline group. These require model support and a configured MLX distributed environment.
- Custom architectures declaring `model_file` require an explicit Ruby `get_model_classes:` callable. The loader never executes architecture files supplied by the checkpoint.

## Use a Hugging Face snapshot

`MlxLm.load` accepts an `owner/repository` ID as well as a path. Local directories take precedence. For an ID, the default cache is `~/.cache/huggingface/hub`. Setting `HF_HOME` changes it to `$HF_HOME/hub`. Setting `HF_HUB_CACHE` overrides both locations. The default revision is `main`. Pinning a commit keeps the tokenizer and weights reproducible across machines.

```ruby
require "mlx_lm"

repo = "mlx-community/SmolLM-135M-Instruct-4bit"
revision = "642e06afe3fab57fd6cc518637c471af0a569e1e"
model, tokenizer = MlxLm.load(repo, revision: revision, download: true)
```

The explicit `download: true` call invokes the [optional `hf` CLI](installation.md#optional-tools) with its configured credentials. Omit it on subsequent runs to use the cached snapshot offline. If you used `hf download --local-dir ./model`, pass `"./model"` directly. The [troubleshooting guide](troubleshooting.md#checkpoint-errors) covers missing snapshots, shards and tokenizers.

## Tokenization and templates

```ruby
ids = tokenizer.encode("Hello", add_special_tokens: false)
puts tokenizer.decode(ids)
messages = [{role: "user", content: "Hello"}]
prompt = tokenizer.apply_chat_template(messages, tokenize: false)
puts prompt
```

Use `tokenize: false` to inspect the rendered text. For [generation](generation-sampling.md), the default `tokenize: true` produces token IDs ready to pass to the model.

`encode_batch` and `batch_decode` work with lists. The wrapper exposes `bos_token`, `eos_token`, their IDs and `eos_token_ids`. To add a stop token, call `tokenizer.add_eos_token` with a token or ID from the current vocabulary. A detokenizer is stateful. Obtain one decoder for an entire stream and call `finalize` once to flush remaining bytes.

```ruby
decoder = tokenizer.detokenizer
ids.each { |id| print decoder.add_token(id) }
print decoder.finalize
```

The built-in default uses ChatML-style markers. DeepSeek V3.2 and Muse Spark have Ruby formatters. A checkpoint may provide `chat_template.jinja` or a template in `tokenizer_config.json`. General templates run in an isolated Python 3 process using Jinja2's immutable sandbox. To use an application-defined Ruby formatter, pass a callable to `TokenizerWrapper.new`.

```ruby
template = lambda do |messages, add_generation_prompt:, **|
  lines = messages.map { |m| m.fetch(:content) }
  lines << "Assistant" if add_generation_prompt
  lines.join("\n")
end
tokenizer = MlxLm::TokenizerWrapper.new("./model", chat_template: template)
```

Thinking and tool-call markers can span multiple token IDs. Use `find_think_start`, `rfind_think_end` and the corresponding token arrays when inspecting a prompt. The 14 built-in tool parsers handle FunctionGemma, Gemma 4, GLM 4.7, JSON tools, Kimi K2/K3, Laguna, LongCat, MiniCPM 5, MiniMax M2, Mistral, Muse Spark, Python-style calls and Qwen3 Coder. They parse data and never execute generated functions.

## Save a model

```ruby
MlxLm::LoadUtils.save("./copy", model, tokenizer, config, max_file_size_gb: 2)
```

The saved index maps parameter names to native safetensor shards. `Config.save` preserves tagged non-finite numbers, removes `_name_or_path` and drops `vision_config` unless `keep_vision_config: true` is set.
