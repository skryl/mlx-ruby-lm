# Installation

[Documentation index](index.md)

[Install from RubyGems](#install-from-rubygems) to use the library in an application. Use a [source checkout](#develop-and-test) to work on the library itself. The package name is `mlx-ruby-lm`. Ruby code uses `require "mlx_lm"`.

## Requirements

Use Ruby 3.4 or newer, Bundler, Git, CMake 3.25 or newer, a C++ compiler and the build dependencies of [MLX Ruby](https://github.com/skryl/mlx-ruby). On Apple silicon, install Xcode with its Metal toolchain. For CPU builds on Ubuntu, install `build-essential`, `patch`, `libopenblas-dev` and `liblapacke-dev`.

The runtime gems are `mlx` (at least 0.33.0.1 and below 0.34), `tokenizers ~> 0.6` and `webrick ~> 1.9`. MLX loads tensors directly. The separate `safetensors` gem is a development dependency for interoperability tests.

### Native gems on Ruby 4.1

**Ruby 3.4 and 4.0 users can skip this section.** Prebuilt extensions for the locked `tokenizers` and `safetensors` gems cover Ruby through 4.0. On Ruby 4.1, install Bundler 4.1.4 or newer, [stable Rust with Cargo](https://www.rust-lang.org/tools/install) and the libclang development files. Ubuntu provides `libclang-dev`. macOS includes libclang in the Xcode toolchain.

These gems pin Rust bindings that predate Ruby 4.1’s changes to match data and typed data. The included [Cargo helper](../script/cargo-ruby41) selects `rb-sys` 0.9.130 and `magnus` 0.8.5 when building the affected versions from source. It passes all other commands through to Cargo unchanged.

Run the setup **before `bundle install`**, in the same shell. First choose the helper location that matches your installation.

From the root of the source checkout, point Cargo at the included script.

```bash
export CARGO="$PWD/script/cargo-ruby41"
```

For a published release, extract the helper from the package before installing it. This lets RubyGems use the helper while it builds the dependencies.

```bash
gem unpack mlx-ruby-lm -v 0.33.0.1
export CARGO="$PWD/mlx-ruby-lm-0.33.0.1/script/cargo-ruby41"
```

For either location, use these settings in the current shell. The final line should print a Cargo version.

```bash
export BUNDLE_FORCE_RUBY_PLATFORM=true
export RB_SYS_STABLE_API_COMPILED_FALLBACK=1
if [ "$(uname -s)" = Darwin ]; then
  export LIBCLANG_PATH="$(dirname "$(xcrun --find clang)")/../lib"
fi
"$CARGO" --version
```

Keep the extracted helper available through the install. Repeat the exports when rebuilding dependencies from a new shell. See [Ruby 4.1 build errors](troubleshooting.md#ruby-41-native-build-errors) if the compiler reports missing Ruby structures or fields.

## Install from RubyGems

Install [mlx-ruby-lm 0.33.0.1](https://rubygems.org/gems/mlx-ruby-lm/versions/0.33.0.1) with `gem install mlx-ruby-lm -v 0.33.0.1`. The gemspec resolves the compatible [MLX runtime](https://rubygems.org/gems/mlx/versions/0.33.0.1) automatically. For a Bundler project, use this Gemfile.

```ruby
source "https://rubygems.org"
gem "mlx-ruby-lm", "~> 0.33.0", ">= 0.33.0.1"
```

```bash
bundle install
bundle exec mlx_lm --version
```

## Verify the runtime

From either a bundled application or a source checkout, check the Ruby, library and native binding versions without downloading a model.

```bash
bundle exec ruby -e '
  require "mlx_lm"
  abort "MLX native extension unavailable" unless MLX.native_available?
  puts "Ruby #{RUBY_VERSION}, mlx-ruby-lm #{MlxLm::VERSION}, mlx #{MLX::VERSION}"
  puts MLX::Core.arange(5).sum.item
'
```

The last line should be `10`. Continue with [your first completion](index.md#generate-your-first-completion), or see [troubleshooting](troubleshooting.md) if the extension fails to load.

## Optional tools

Local, plain-text generation runs in Ruby with native MLX. Two optional features use external tools.

| Feature | Requirement |
| --- | --- |
| Download a model with `download: true` or `--download` | The `hf` CLI from `huggingface_hub` on your `PATH`. A local directory or [cached snapshot](loading-tokenization.md#use-a-hugging-face-snapshot) works offline. |
| Render a checkpoint's Jinja chat template | `python3 -I` with Jinja2 3.1.6 or newer. Alternatively, supply a [Ruby formatter](loading-tokenization.md#tokenization-and-templates). |

To install both tools in a dedicated Python environment, run the following from your project directory. Keep the environment active when launching Ruby so the subprocesses find the same executables.

```bash
python3 -m venv .venv-lm
source .venv-lm/bin/activate
python3 -m pip install huggingface_hub 'Jinja2>=3.1.6'
```

## Select a device

The default device is CPU. Set `MLX_DEFAULT_DEVICE=gpu` before loading the gem to request an available GPU. A system without a GPU can fall back to CPU. Verify the device if GPU execution is required.

```bash
MLX_DEFAULT_DEVICE=gpu bundle exec ruby -e '
  require "mlx_lm"
  mx = MLX::Core
  abort "GPU unavailable" unless mx.is_available(mx.gpu) && mx.default_device == mx.gpu
  p mx.device_info(mx.gpu)
'
```

## Develop and test

The two first-level submodules pin the Python model reference and Ruby binding source. Bundler builds the exact Git revision of the binding with its native submodules. The command below checks out `main`. Add `--branch v0.33.0.1` after `git clone` to reproduce the release.

```bash
git clone https://github.com/skryl/mlx-ruby-lm.git
cd mlx-ruby-lm
git submodule update --init
```

On Ruby 4.1, complete the [native setup](#native-gems-on-ruby-41) now. Then install the bundle and invoke the Ruby CLI directly.

```bash
bundle install
bundle exec ruby exe/mlx_lm --version
```

You can now [verify the runtime](#verify-the-runtime) and use the library. To work on the implementation, install the Python reference environment and run the development checks separately.

```bash
bundle exec rake test:deps
export PATH="$PWD/.venv-test/bin:$PATH"
bundle exec rake parity:inventory_check
bundle exec rake "test:all[cpu]"
bundle exec rake test:gem
```

The CPU and Metal workflows test Ruby 3.4, 4.0 and 4.1. Each uses Python 3.12, MLX 0.33.0 and the checked-out MLX LM v0.32.2 submodule. The full CPU task runs the parity tests plus ONNX compatibility and export checks. The gem test installs into an isolated directory and executes a native forward pass.

On a machine with an active GPU, run the same parity tests with a strict device check.

```bash
MLX_DEFAULT_DEVICE=gpu DEVICE=gpu MLX_REQUIRE_GPU=1 bundle exec rake test:parity
```

The [GPU workflow](https://github.com/skryl/mlx-ruby-lm/actions/workflows/gpu.yml) probes the hardware and verifies a device operation first. ONNX export probes use CPU subprocesses.

See [release checks](release.md) for package contents and publication order.
