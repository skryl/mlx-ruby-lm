# Loading and tokenization

[Documentation index](index.md)

## Read a checkpoint

```ruby
require "mlx_lm"

model, tokenizer, config = MlxLm.load(
  "./model", return_config: true, lazy: true,
  tokenizer_config: {eos_token: "<|endoftext|>"}
)
```

A local model directory contains `config.json`, `tokenizer.json` and `model*.safetensors`. If present, `model.safetensors.index.json` selects the shards. The loader reads them with native MLX, resolves the architecture, runs its checkpoint sanitization, creates any quantized modules and validates the parameter names and shapes. `lazy: true` leaves evaluation to the first operation. For a deliberately partial model, call `LoadUtils.load_model(path, strict: false)`.

- `MlxLm.load(path)` returns `[model, tokenizer]`. Add `return_config: true` for the merged configuration.
- `LoadUtils.load_model(path)` returns `[model, config]` and needs no tokenizer.
- `LoadUtils.load_tokenizer(path)` creates just the tokenizer.
- `model_config:` and `tokenizer_config:` override settings. `generation_config.json` can supply EOS IDs.
- `adapter_path:` applies `adapter_config.json` and `adapters.safetensors`. Invalid adapter keys or shapes raise an error.
- `LoadUtils.sharded_load` accepts tensor and pipeline groups. `pipeline_load` selects the default pipeline group. These require model support and a configured MLX distributed environment.

For a Hugging Face repository ID, `revision:` chooses a local snapshot using `HF_HUB_CACHE` or `HF_HOME`. Pass `download: true` for an explicit `hf download` call. The CLI handles credentials. A custom architecture named in a checkpoint needs an explicit Ruby `get_model_classes:` callable.

## Tokenization and templates

```ruby
ids = tokenizer.encode("Hello", add_special_tokens: false)
puts tokenizer.decode(ids)
tokenizer.add_eos_token("50256")
messages = [{role: "user", content: "Hello"}]
prompt = tokenizer.apply_chat_template(messages, tokenize: false)
```

`encode_batch` and `batch_decode` work with lists. The wrapper exposes `bos_token`, `eos_token`, their IDs and `eos_token_ids`. A detokenizer is stateful. Obtain one decoder for an entire stream and call `finalize` once to flush remaining bytes.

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
