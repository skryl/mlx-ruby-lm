# Compare model forward passes with Python

[Model internals](model-internals.md) · [Architecture keys](models.md#architecture-keys)

The [architecture benchmark](../benchmark/architectures.rb) compares Ruby and
Python on the same small, seeded text models. It measures a complete forward
pass, from integer token IDs to evaluated vocabulary logits. This exposes the
cost of building and running a model on small inputs. For cached decoding and
token generation on trained weights, use the [checkpoint benchmark](evaluation-conversion.md#benchmarking).

## Run from a source checkout

Follow [installation](installation.md) for the native build prerequisites.
Use Python 3.11 or newer. Fetch the second Python revision once for the four
models added after MLX LM 0.32.2. The harness reads temporary Git archives of
the two pinned revisions. It leaves the submodule checkout in place.

```bash
git submodule update --init mlx-lm
git -C mlx-lm fetch --no-tags origin bd0c171d51c5791b9640688ae23b915cf3fdf4b5
bundle install
bundle exec rake test:deps
export PYTHON_BIN="$PWD/.venv-test/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1

# Quick coverage check for one release model and one newer model
bundle exec ruby benchmark/architectures.rb --models llama,qwen4_exp \
  --device cpu --rounds 2 --warmup 4 --calls 4 --output tmp/smoke.json

# Full suite
bundle exec ruby benchmark/architectures.rb --device cpu --output tmp/forward-cpu.json
bundle exec ruby benchmark/architectures.rb --device gpu --output tmp/forward-metal.json
```

Use the GPU command on a Metal Mac. Both workers verify the requested device
before timing. There is no CPU fallback for a missing GPU. Keep the machine
otherwise idle and run the two commands sequentially. The first run can
include native kernel compilation during setup. The harness retains the
libraries' compilation settings and records `MLX_DISABLE_COMPILE` when set.

For an installed-gem comparison, keep the benchmark checkout and its Python
environment. From a separate directory with the installed Ruby gems active,
run the same driver by absolute path without `bundle exec`. The Ruby worker
uses `require "mlx_lm"` and inherits Bundler, `GEM_PATH` and `RUBYLIB`. Check
`ruby.libraries` and `ruby.cached_gem_sha256` in the JSON before comparing runs.

```bash
suite=/path/to/mlx-ruby-lm
PYTHON_BIN="$suite/.venv-test/bin/python" ruby "$suite/benchmark/architectures.rb" \
  --device cpu --output installed-cpu.json
```

Use `--reference PATH` for a separate local MLX LM Git repository. Run
`ruby benchmark/architectures.rb --help` for the remaining options.

## What gets timed

1. The runner checks [fixture coverage](../test/model_coverage.rb) against
   the Ruby registry. Each of the 130 architecture keys counts once. The
   Python reference is [0.32.2](https://github.com/ml-explore/mlx-lm/tree/93e6d4a6447b3080861985947f0820e76fcb957d)
   for 126 models and [bd0c171](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5)
   for Apertus 1.5, Flint, LFM3 and Qwen4 Exp.
2. Both processes strictly load one shared safetensors checkpoint, select
   evaluation mode and use the same four batch-one prompts. Each prompt has
   six token IDs except for OLMo, which uses one in both runtimes to avoid the
   Python release's multi-token mask error. The text decoder runs without a
   prompt cache, including for multimodal architectures.
3. Both workers evaluate all four prompts for the initial logit check, then
   run eight warmup calls each. The default is eight paired rounds of 32
   forward calls per runtime. Only one worker runs at a time. Ruby and Python
   alternate who runs first. Prefer an even number of rounds.
4. In `--mode sustained`, each worker builds four independent forward graphs
   and evaluates all four outputs together before continuing. In `--mode sync`,
   it evaluates each output immediately. Both modes time completed work on a
   monotonic clock. Setup, file operations, interprocess communication and
   comparisons are outside the measured loop.
5. The runner compares shapes, dtypes and every logit before timing and for
   the last timed group. The absolute tolerance is `1e-4`, or `1e-3` for
   Prism and Muse Spark. Nonfinite outputs fail except for matching negative
   infinities at Phi-3-small's dummy token IDs.

On CPU, Python BitNet uses the unpacking and matrix multiplication reference
and Muse Spark uses the upstream reference formulas for Metal-only kernels.
Their rows carry explicit notes and count toward the overall result.

## Read the report

`models[].pairs` contains both elapsed totals in nanoseconds and which worker
went first. `ruby_ms` and `python_ms` are independent median times per forward.
The model's `speedup` is the median of the paired **Python time / Ruby time**
ratios. A value of 1 means equal speed. At 0.8, Ruby takes 1.25 times as long.

- `summary.speedup.geomean` gives every model equal weight. The report also
  shows an arithmetic mean, median, percentiles, extremes and the count
  `at_least_python`. `summary.ruby_over_python` summarizes the inverse factors.
- `summary.families` splits models by [token mixer and expert routing](../benchmark/architecture_metrics.rb).
  Each fixture belongs to one family. Recurrent and hybrid cases include
  state-space, linear attention and convolutional mixers.
- With at least two pairs in each order, `geomean_interval` reports a 95%
  bootstrap interval. It resamples whole pairs within each model and run
  order, using 2,000 replicates and a fixed seed. This describes variation
  across the measured rounds on this host. It excludes hardware, model size
  and prompt changes.

`--models` marks a subset. A worker error, timeout or parity mismatch gives
a nonzero exit. Completed rows remain in the report. The runner withholds
the aggregate if any requested model is missing or failed. Compare only
matching workloads, devices and settings.
