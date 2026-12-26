# Installation

[Documentation index](index.md)

## Requirements

Use Ruby 3.4 or newer, Bundler, Git, CMake 3.25 or newer, a C++ compiler and the build dependencies of [MLX Ruby](https://github.com/skryl/mlx-ruby). On Apple silicon, install Xcode with its Metal toolchain. For CPU builds on Ubuntu, install `build-essential`, `patch`, `libopenblas-dev` and `liblapacke-dev`.

The runtime gems are `mlx ~> 0.33.0`, `tokenizers ~> 0.6` and `webrick ~> 1.9`. MLX loads tensors directly. The separate `safetensors` gem is a development dependency for interoperability tests.

### Native gems on Ruby 4.1

Prebuilt extensions for the locked `tokenizers` and `safetensors` gems cover Ruby through 4.0. On Ruby 4.1, install Bundler 4.1.4 or newer, stable Rust with Cargo and the libclang development files. Ubuntu provides `libclang-dev`. macOS includes libclang in the Xcode toolchain.

These gems pin Rust bindings that predate Ruby 4.1’s changes to match data and typed data. The included [Cargo helper](../script/cargo-ruby41) selects `rb-sys` 0.9.130 and `magnus` 0.8.5 when building the affected versions from source. It passes all other commands through to Cargo unchanged.

Run the following in your shell before installing the gems. From a source checkout, use `export CARGO="$PWD/script/cargo-ruby41"`. For a published release, extract the same helper from the package first.

```bash
gem unpack mlx-ruby-lm -v 0.33.0
export CARGO="$PWD/mlx-ruby-lm-0.33.0/script/cargo-ruby41"
```

In either case, use these settings for `bundle install` or `gem install` on Ruby 4.1.

```bash
export BUNDLE_FORCE_RUBY_PLATFORM=true
export RB_SYS_STABLE_API_COMPILED_FALLBACK=1
if [ "$(uname -s)" = Darwin ]; then
  export LIBCLANG_PATH="$(dirname "$(xcrun --find clang)")/../lib"
fi
```

## Install from RubyGems

Once this version is published, add it to your project or install it with `gem install mlx-ruby-lm -v 0.33.0`. The gemspec resolves the compatible MLX runtime automatically.

```ruby
source "https://rubygems.org"
gem "mlx-ruby-lm", "~> 0.33.0"
```

```bash
bundle install
bundle exec ruby -e 'require "mlx_lm"; abort unless MLX.native_available?'
bundle exec mlx_lm --version
```

The upstream model source tree is used for development comparisons. Normal model inference runs in Ruby. General Jinja templates use `python3 -I` with Jinja2 3.1.6 or newer. Install Jinja2 in the active virtual environment or provide `chat_template:` as a callable to `TokenizerWrapper`. Explicit remote downloads use `hf download` from `huggingface_hub`.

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

Check out the revision to test. Before the 0.33.0 merge, add `--branch update/mlx-0.33.0` to `git clone`. The two first-level submodules pin the Python model reference and Ruby binding source. Bundler builds the exact Git revision of the binding with its native submodules. This path works before RubyGems publication.

```bash
git clone https://github.com/skryl/mlx-ruby-lm.git
cd mlx-ruby-lm
git submodule update --init
bundle install
bundle exec ruby exe/mlx_lm --version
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
