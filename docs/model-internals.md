# Model internals

[Documentation index](index.md)

These interfaces help with model development. Prefer the [public Ruby API](ruby-apis.md) for application code.

## Load an architecture

```ruby
require "mlx_lm"

config = MlxLm::Config.load("./model")
model_class, args_class = MlxLm::Models.get_classes(config)
args = args_class.from_dict(config)
model = model_class.new(args)
p model.layers.length
```

This creates untrained weights. `MlxLm.load` additionally reads the checkpoint, handles model-specific `sanitize` transformations, installs quantized projections as needed and validates keys and shapes. To add an architecture, define an argument class derived from `BaseModelArgs`, implement the MLX module and call `Models.register` from the model file. Load that file from `lib/mlx_lm.rb`.

A decoder accepts integer tokens shaped `[batch, sequence]`, usually with an optional `cache:`, and returns logits shaped `[batch, sequence, vocabulary]`. Model-specific `make_cache` methods can combine attention, convolution and recurrent states. Keep the layer list consistent with the cache layout and the original checkpoint indices.

## Attention and positions

- `Models.create_attention_mask(hidden, cache, window_size:, return_array:)` consults the representative layer cache, including offsets and padding. A plain causal mask can use the string `"causal"` or an explicit array. Choose the appropriate layer when attention patterns alternate.
- `Models.scaled_dot_product_attention` dispatches dense or quantized attention according to the supplied cache. In grouped-query attention the number of query heads must be a multiple of the KV head count. Quantized attention rejects attention sinks.
- `Models.initialize_rope` resolves the checkpoint's scaling configuration. `Models.apply_yarn_mscale` adjusts the attention scale. `YarnRoPE#call` accepts `offset:`, `scale:` and `inverse:`.
- `Models::PipelineMixin#pipeline(group, split: nil)` selects the layers assigned to each rank and preserves parameter indices. Rank zero owns the final stages. A custom split must cover every layer with a positive count per rank. Only models implementing the appropriate sharding and communication hooks support distributed execution.

## Experts and recurrent state

`Models::SwitchLayers` uses indexed matrix products for stacked expert parameters. `SwitchGLU` accepts a custom activation, including `Activations::SwigluOAI`. Routed checkpoints can require stacked weights, per-expert quantization metadata or architecture-specific expert names.

`Models::GatedDelta.gated_delta_update` supports lower-bounded decay and optional negative eigenvalues. Its native path handles unmasked inputs. A masked update uses MLX operations to preserve state at padded positions. `Models::SSM.ssm_attn` supports chunked sequences, masks and lengths. A one-token update with existing state can use the Metal kernel on a compatible device. The same recurrence is implemented with portable MLX operations.

The shared helpers in `models/shared` cover convolution, FP8 expansion, latent attention, expert selection and model-specific decoder components. `MlxLm::Kernels` implements the MLX LM routing, residual normalization and query/key operations with MLX arrays.

## Verify a change

Use a small configuration that exercises the model's actual attention and feed-forward paths. `test/model_parity_helpers.rb` creates a seeded Python checkpoint, loads it strictly in Ruby and compares logits for an entire sequence, cached prefill and one-token decode. Separate tests cover checkpoint transformations and specialized caches. Avoid treating registration or output shape alone as evidence of numerical parity.

```bash
bundle exec rake parity:inventory_check
bundle exec rake test:parity
bundle exec rake onnx:report
```

The four newer models and twelve additional configurations of existing architectures have separate checked-in checkpoints and logits from [MLX LM at bd0c171](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5). Tests read these fixtures offline. To regenerate them with the test environment activated, fetch that revision in the submodule and run the generator. It reads a Git archive, leaving the release checkout in place.

```bash
git -C mlx-lm fetch origin bd0c171d51c5791b9640688ae23b915cf3fdf4b5
python3 test/fixtures/main_models/generate.py
```

The inventory compares architecture filenames and aliases with the pinned Python submodule. Regenerate it using `bundle exec rake parity:inventory` after an intentional registry change. The ONNX report command builds tiny graphs in isolated CPU processes. `bundle exec rake "onnx:report[all]"` additionally runs all CPU tests and checks full export for every registered architecture. Compatibility reports describe graph operators for the fixture shapes. They cannot establish equivalence for every checkpoint or sequence length.

For paired timing across the same miniature models, see [Compare model forward passes with Python](architecture-benchmarks.md).

## Repeated inference

Calling `model.eval` selects inference behavior. On supported MLX bindings,
the fourth consecutive plain forward with the same token shape, dtype and
stream prepares one reusable graph. A new signature replaces the old one.
Each call still computes the full output using its current token IDs and
weights. No prompt or logits are memoized.

Both CPU and GPU replay lazy MLX primitives. For long-running Metal workloads
with a stable input shape, set `MLX_LM_FUSE_INFERENCE=1` before starting Ruby
to fuse operations across the model. Fusion adds compilation time for each
new shape and can improve throughput after warmup. This option leaves CPU
execution, cached generation and individual layer optimizations unchanged.

The model checks parameter handles, child layers, configuration and forward
methods before reuse. Changing them discards the graph. Training, tracing,
custom layers and explicit masks or embeddings use ordinary dispatch.
Generation uses a separate path that updates the live prompt cache.

Use `MLX::Core.disable_compile` for eager execution when debugging custom
layers or changing behavior outside the model's own state. Call
`MLX::Core.enable_compile` to enable fresh traces. Both settings apply
to the process. For performance comparisons, measure setup separately
from repeated calls.

## Cached decoding on Metal

When loading an eligible dense decoder with the default strict, eager
loader, adjacent projection weights can share storage. The query, key and
value projections share one allocation. The gate and up projections share
another. Each parameter keeps its name, shape and dtype. Single-token
inference reads each group in one operation. The decoder checks for changed
layers and weights before reusing a group. Use `lazy: true` to keep the
original file-backed tensors until evaluation.

The decoder passes the live position and weights to the graphs on either
side of the cache update. Each request owns its cache. Growing the cache,
using a custom projection or applying a transform keeps the ordinary Ruby
path available.

## Compare ONNX Runtime with Ruby

The optional `onnx:runtime` task checks the exported logits on CPU. Install the following Python packages in a virtual environment. They are separate from the normal Ruby runtime and CI dependencies.

```bash
python3 -m pip install "onnx==1.24.0" "onnxruntime==1.32.0"
bundle exec rake onnx:runtime
```

To compare selected architectures, use `bundle exec rake "onnx:runtime[flint,qwen4_exp]"`. Set `ONNX_PYTHON` to the Python interpreter containing those packages if it differs from `python3`.

The task seeds each model with 101, runs the same three input tokens through Ruby and the exported graph, and invokes the full ONNX checker. It compares the output shape and all finite logits with runtime optimizations disabled and enabled. Both the absolute and relative tolerance are `2e-5`. The command fails on a mismatch or non-finite value and removes its temporary graphs on exit.
