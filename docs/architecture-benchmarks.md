# Compare model forward passes with Python

[Full performance comparison](../README.md#performance) · [Model internals](model-internals.md) · [Architecture keys](models.md#architecture-keys)

The [architecture benchmark](../benchmark/architectures.rb) compares Ruby and
Python on the same small, seeded text models. It measures a complete forward
pass, from integer token IDs to evaluated vocabulary logits. This exposes the
cost of building and running a model on small inputs. For generation on
trained weights, use the [paired checkpoint benchmark](#trained-checkpoints).
The [Ruby CLI benchmark](evaluation-conversion.md#benchmarking) measures
one model without a Python worker.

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

# Linux only, to match the MLX shared library and BLAS implementation
if [ "$(uname -s)" = Linux ]; then
  runtime=$("$PYTHON_BIN" -I -c 'import mlx.core, pathlib; print(pathlib.Path(mlx.core.__file__).parent / "lib")')
  export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export BENCHMARK_MLX_LIBRARY="$runtime/libmlx.so"
fi

# Quick coverage check for one release model and one newer model
bundle exec ruby benchmark/architectures.rb --models llama,qwen4_exp \
  --device cpu --rounds 2 --warmup 4 --calls 4 --output tmp/smoke.json

# Full suite
bundle exec ruby benchmark/architectures.rb --device cpu --profile --output tmp/forward-cpu.json
bundle exec ruby benchmark/architectures.rb --device gpu --profile --output tmp/forward-metal.json

# Wait for each forward pass separately
bundle exec ruby benchmark/architectures.rb --device cpu --mode sync --profile --output tmp/sync-cpu.json
bundle exec ruby benchmark/architectures.rb --device gpu --mode sync --profile --output tmp/sync-metal.json
```

Use the GPU command on a Metal Mac. Both workers verify the requested device
before timing. There is no CPU fallback for a missing GPU. Keep the machine
otherwise idle and run the two commands sequentially. The first run can
include native kernel compilation during setup. The harness retains the
libraries' compilation settings and records `MLX_DISABLE_COMPILE` when set.
The Linux workers verify the shared library in `/proc/self/maps` when
`BENCHMARK_MLX_LIBRARY` is set. Different BLAS builds can affect both timing
and floating-point rounding. Leave these environment variables scoped to
the comparison shell.

If a logit check narrowly misses its tolerance on Linux, check the two
libraries before changing the model. In a separate installation check,
`qwen3_next` differed by `0.00010216` when Ruby used OpenBLAS and Python
used the wheel's BLAS. The same difference occurred with the 0.33.0 gems.
With either MLX library shared by both workers, the logits matched exactly.

For an installed-gem comparison, keep the benchmark checkout and its Python
environment. On Linux, keep the shared library settings above. From a
separate directory with the installed Ruby gems active,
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

## Check the README results

The [README tables](../README.md#performance) round the results for display.
The CSV files preserve the measurements for each device. `branch` refers to
the optimized source and `published` to the 0.33.0 gems. Each has its own
paired Python measurements on the same runner.

- [Architecture pairs](benchmarks/architecture-pairs.csv) record the order
  and total nanoseconds for each runtime over 32 calls. Select one device,
  comparison, mode and model. Divide `python_32_calls_ns` by
  `ruby_32_calls_ns` in each row and take the median of those eight ratios.
  For the suite average, take the geometric mean of the 130 model ratios.
- [Architecture summaries](benchmarks/architectures.csv) contain the paired
  ratios, milliseconds per forward, logit errors and fixture digests. The
  `_sync_` fields use one evaluation per forward. Other fields use groups
  of four. The `all_calls_ms` totals include the initial four forwards,
  eight warmups and all eight timed rounds. The `graph_us`, `eval_us` and
  `peak_kib` fields come from a separate profile and report time per call
  and peak MLX memory growth over the profile.
- [Checkpoint requests](benchmarks/checkpoint-requests.csv) list the
  generated IDs, time in seconds, memory in bytes and collection counts.
  Select `phase=measured` for the six requests per runtime. Pair numbers
  start at one within each phase.
- [Checkpoint summaries](benchmarks/checkpoints.csv) report median time
  to first token in milliseconds, median throughput in tokens per second
  and median peak MLX memory in MiB. Each speed ratio divides Ruby's
  median throughput by Python's for the same checkpoint.

## Setup and memory

The per-model `initial_ns` values cover the first group of four forwards
through evaluation, after model loading. They include any graph setup or
kernel compilation triggered by that group. `warmup_ns` covers the subsequent
warmup calls. Each runtime keeps its process alive across architectures.
For one-off requests, account for setup before drawing conclusions from
the steady-state ratio.

`--profile` adds a separate instrumented round after the output checks.
The workers collect garbage and reset the MLX peak counters before this
round. `profile` separates time building graphs from time in `eval`. It
also records active and peak MLX bytes and Ruby object allocations. The
evaluation interval includes dispatch and waiting for the device. It
does not isolate kernel time. These timings never enter the speed ratio.

For eligible [stateless inference](model-internals.md#repeated-inference),
Ruby can reuse the graph while passing live inputs and weights. To measure
eager dispatch in both workers, start the command with
`MLX_DISABLE_COMPILE=1`. Use the same setting for the complete comparison.

On Metal, `MLX_LM_FUSE_INFERENCE=1` asks MLX to fuse operations across
the whole stateless model before replay. Compare both the
first group of calls and the repeated timings when evaluating this option.
The workflow input `compare_fusion` or the push marker `[compare fusion]`
adds a separate run with this setting to the Metal artifact.

## Trained checkpoints

The [checkpoint manifest](../benchmark/checkpoints/models.json) pins model
revisions, file digests and 128 prompt IDs for SmolLM-135M-Instruct (4-bit),
SmolLM2-135M-Instruct (BF16) and Qwen3-0.6B (4-bit). Allow about 670 MiB for
the public weights. Run the following from the same checkout and shell as
above. Use `--device gpu` on Apple silicon with Metal.

```bash
"$PYTHON_BIN" -I benchmark/checkpoints/get_models.py tmp/checkpoints
"$PYTHON_BIN" -I benchmark/checkpoints/bench.py --device cpu --bundle \
  --models tmp/checkpoints --output tmp/checkpoints-cpu.json
```

The download step checks each SHA-256 digest. The benchmark verifies them
again and loads the files offline. `--bundle` selects the Ruby checkout.
Omit it to test installed gems. Use `--only SmolLM2` for a quick check.
Each model gets two warmups and six measured pairs in alternating order.
The clock starts with existing token IDs and a fresh cache. Time to first
token includes prompt processing and the generator's initial lookahead.
Prompt throughput divides 128 by that time. Decode throughput counts the
following 32 greedy tokens. The benchmark retains every token ID and fails
if any repetition or language produces a different sequence.

Each sample also reports MLX active, peak and cached memory in bytes, along
with garbage collection counts. The workers reset the peak before each
request and read the counters after timing and synchronization. Neither
worker forces collection between requests. Active memory can include
results still held by the runtime from an earlier request.

Add `--profile` to run each generator once more after timing and check its
token IDs. Each row under `profile` records when a token was emitted,
memory use and the cumulative collection count. Generation queues one
token ahead, so `model_ns` measures the next forward call on the host.
`sample_submit_wait_ns` covers sampling, submission and waiting for
the current token. Both intervals can overlap device execution.

The [performance workflow](../.github/workflows/performance.yml) runs the
architecture comparison on Linux CPU and macOS Metal. It also runs the
three checkpoints on Metal. The `cpu_checkpoints` option includes the
longer Linux generation run. `compare_sync` adds a second architecture
comparison that waits for each output before starting the next forward
pass. `compare_release` repeats the selected measurements with
checksum-verified published gems on the same runner. On a push to
`perf/python-parity`, the head commit markers `[cpu checkpoints]`,
`[compare sync]` and `[compare release]` select those options.
The uploaded JSON and
`environment.txt` record the device, revisions and individual trials.
