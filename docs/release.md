# Preparing a RubyGems release

[Documentation index](index.md)

The version lives in `lib/mlx_lm/version.rb`. For 0.33.0.1, the `mlx` gem must be at least 0.33.0.1 and below 0.34. The native MLX runtime is 0.33.0. The Python reference is MLX LM v0.32.2. Four later models and twelve checkpoint variants use [separate reference fixtures](model-internals.md) pinned to bd0c171. The development Gemfile and gitlink pin the binding used for tests. RubyGems installs the dependencies from `mlx-ruby-lm.gemspec`, so a consumer needs no Git branch, submodules or Python model checkout.

## Build and verify locally

Start in a clean source checkout with the native [build prerequisites](installation.md). These commands do not tag, push or publish anything.

```bash
git submodule update --init
bundle install
bundle exec rake test:deps
export PATH="$PWD/.venv-test/bin:$PATH"
bundle exec rake parity:inventory_check
bundle exec rake "test:all[cpu]"
bundle exec rake test:gem
```

The CPU suite checks model parity, generation, conversion, adapter training, serving and ONNX export. For CPU logit comparisons after export, run the [optional ONNX Runtime check](model-internals.md#compare-onnx-runtime-with-ruby). On a Mac with Metal, run a separate pass that fails if MLX selects CPU.

```bash
MLX_DEFAULT_DEVICE=gpu DEVICE=gpu MLX_REQUIRE_GPU=1 bundle exec rake test:parity
```

`bundle exec rake gem:build` builds the package alone with strict RubyGems validation. `bundle exec rake test:gem` builds it, verifies its contents, prints SHA-256, installs the package under `tmp/gem_home` and runs both a model forward pass and the packaged CLI. The isolated test uses the runtime dependencies resolved by Bundler. It works before the matching `mlx` gem becomes available on RubyGems.

Check the artifact independently of the source checkout.

```bash
gem specification ./mlx-ruby-lm-0.33.0.1.gem version
gem specification ./mlx-ruby-lm-0.33.0.1.gem dependencies
gem specification ./mlx-ruby-lm-0.33.0.1.gem files
```

## Publication order

1. Confirm the default branch contains the exact commits tested on CPU and Metal. Confirm the changelog, gemspec and lockfile agree on the new version.
2. Check that the target version is unused on [RubyGems](https://rubygems.org/gems/mlx-ruby-lm/versions) and that a compatible [mlx gem](https://rubygems.org/gems/mlx/versions) has been published.
3. Publish the verified artifact with the RubyGems trusted publisher on the release branch. The test workflows on `main` have read-only access. For manual publication, `gem:push` builds a new package and verifies it before invoking RubyGems.
4. In a fresh project, confirm that `gem "mlx-ruby-lm", "~> 0.33.0", ">= 0.33.0.1"` resolves through RubyGems and that `bundle exec mlx_lm --version` reports the intended version.
