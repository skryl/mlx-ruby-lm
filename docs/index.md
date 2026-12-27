# mlx-ruby-lm 0.33.0.1

Run a language model from Ruby, stream replies, serve HTTP requests or fine-tune adapters. This release uses MLX Ruby 0.33.x. It covers the 126 architectures in Python MLX LM 0.32.2 and [four newer architectures](models.md#models-added-after-the-python-release).

## Generate your first completion

[Install the gem or use the source checkout](installation.md). On Ruby 4.1, [prepare the native extensions](installation.md#native-gems-on-ruby-41) before installing dependencies. Run the examples from the directory containing your Gemfile.

If you have a [local checkpoint](loading-tokenization.md#read-a-checkpoint), skip the download and substitute its directory for `./model` below. You can work offline.

For a first model, use the optional [Hugging Face CLI](installation.md#optional-tools) to download this small 4-bit checkpoint into a fresh `./model` directory. The revision matches one of the [published checkpoints compared with Python](models.md#published-checkpoints).

```bash
hf download mlx-community/SmolLM-135M-Instruct-4bit \
  --revision 642e06afe3fab57fd6cc518637c471af0a569e1e \
  --local-dir ./model --include '*.json' 'model*.safetensors' '*.jinja'
```

Use a plain prompt first. Zero temperature selects the most likely next token at each step. In a source checkout, replace `bundle exec mlx_lm` with `bundle exec ruby exe/mlx_lm`.

```bash
bundle exec mlx_lm generate --model ./model --ignore-chat-template \
  --prompt "The capital of France is" --temp 0 --max-tokens 12
```

The equivalent Ruby call returns the completion as a string. Save this as `complete.rb` and run `bundle exec ruby complete.rb`.

```ruby
require "mlx_lm"

model, tokenizer = MlxLm.load("./model")
puts MlxLm.generate(model, tokenizer, "The capital of France is", max_tokens: 12)
```

## Send a chat message

For an instruction-tuned model, let the checkpoint format the conversation. Append this example to `complete.rb` to reuse the loaded weights. The template returns token IDs by default. Passing those IDs directly to the generator preserves the template's special tokens.

```ruby
messages = [{role: "user", content: "What is the capital of France?"}]
prompt = tokenizer.apply_chat_template(messages, enable_thinking: false)
MlxLm.stream_generate(model, tokenizer, prompt, max_tokens: 12).each do |part|
  print part.text
end
puts
```

General Jinja templates require [Python and Jinja2](installation.md#optional-tools). For an interactive session, use `bundle exec mlx_lm chat --model ./model`.

## Find the right guide

| Goal | Guides |
| --- | --- |
| Get started or fix a build | [README](../README.md) · [Installation](installation.md) · [Troubleshooting](troubleshooting.md) |
| Choose weights, identify a model or read the verification results | [Model coverage](models.md) · [Checkpoint files and tokenization](loading-tokenization.md) |
| Use the library or a shell | [Ruby API](ruby-apis.md) · [Command line](cli.md) |
| Control sampling, batching, stopping or prompt reuse | [Generation and sampling](generation-sampling.md) · [Cache](cache.md) |
| Serve text completions or chat | [HTTP server](server.md) |
| Compare Ruby and Python inference | [Results for all 130 architectures and three checkpoints](../README.md#performance) · [Run the benchmarks](architecture-benchmarks.md) |
| Reduce memory use, convert weights or time one model | [Quantization](quantization.md) · [Evaluation and conversion](evaluation-conversion.md) |
| Train, load or merge an adapter | [LoRA and DoRA](lora.md) |
| Develop a model or compare exported logits | [Model internals and ONNX Runtime](model-internals.md) |
| Upgrade or prepare a package | [Changes in 0.33.0.1](../CHANGELOG.md) · [Release checks](release.md) · [Third-party notices](third-party.md) |
