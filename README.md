# mlx-ruby-lm

[![Tests](https://github.com/skryl/mlx-ruby-lm/actions/workflows/ci.yml/badge.svg)](https://github.com/skryl/mlx-ruby-lm/actions/workflows/ci.yml) [![Gem Version](https://badge.fury.io/rb/mlx-ruby-lm.svg)](https://rubygems.org/gems/mlx-ruby-lm)

Load a language model from a local checkpoint, generate and stream text, fine-tune adapters and serve OpenAI-style requests in Ruby.

Version 0.33.0 targets **MLX Ruby 0.33.0** and the released [MLX LM 0.32.2](https://github.com/ml-explore/mlx-lm/tree/v0.32.2) reference. Its 130 registered architectures include every model in that release plus Apertus 1.5, Flint, LFM3 and Qwen4 Exp from [MLX LM at bd0c171](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5). See [model coverage](docs/models.md) for the numerical tests and limitations.

## Installation

Use Ruby 3.4 or newer. On Ruby 4.1, [prepare the Rust extensions](docs/installation.md#native-gems-on-ruby-41) first. To install [0.33.0 from RubyGems](https://rubygems.org/gems/mlx-ruby-lm/versions/0.33.0), run `gem install mlx-ruby-lm -v 0.33.0`. For a Bundler project, add this line to your Gemfile and run `bundle install`.

```ruby
gem "mlx-ruby-lm", "~> 0.33.0"
```

The gem installs a compatible MLX Ruby runtime automatically. A [development checkout](docs/installation.md#develop-and-test) pins an exact revision of MLX Ruby 0.33.0.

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

## Documentation

- [Installation and tests](docs/installation.md)
- [Ruby API](docs/ruby-apis.md)
- [Models](docs/models.md)
- [Generation and sampling](docs/generation-sampling.md)
- [Server](docs/server.md)
- [All documentation](docs/index.md)
- [Package and release checks](docs/release.md)
- [Changes in 0.33.0](CHANGELOG.md)

## License

Distributed under the [MIT license](LICENSE.txt). See the [upstream MLX LM notice](docs/third-party.md).
