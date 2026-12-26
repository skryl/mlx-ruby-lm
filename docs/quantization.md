# Quantization

[Documentation index](index.md)

## Convert a checkpoint

```ruby
require "mlx_lm"

MlxLm.convert("./model", mlx_path: "./model-4bit", quantize: true,
              q_mode: "affine", q_group_size: 64, q_bits: 4)
MlxLm.convert("./model-4bit", mlx_path: "./dense", dequantize: true, dtype: "float16")
```

A conversion creates a new directory with shards, their index, model configuration and tokenizer. Quantization and dequantization are mutually exclusive. Passing `adapter_path:` merges the adapter before writing the output. Casting supports `float16`, `bfloat16` and `float32`, with model-specific exceptions.

## Formats

| Mode | Default group size | Default bits |
| --- | ---: | ---: |
| `affine` | 64 | 4 |
| `mxfp4` | 32 | 4 |
| `mxfp8` | 32 | 8 |
| `nvfp4` | 16 | 4 |

The loader inspects the width of packed uint32 weights, scale shapes and scale dtypes to infer each tensor's format. Per-layer settings in the configuration take precedence. Supported routed NVFP4 projections can use per-expert global scales. Some checkpoints require extra architecture-specific transformations, such as FP8 block expansion.

`Quantize.transform_awq_weights` repacks the supported contiguous-group 4-bit AWQ layout. Non-contiguous group indices and unsupported formats raise an error. Confirm the source tensor layout before importing an external checkpoint.

## Quantize an in-memory model

```ruby
model, tokenizer, config = MlxLm.load("./model", return_config: true)
model, config = MlxLm::Quantize.quantize_model(
  model, config, group_size: 64, bits: 4,
  quant_predicate: ->(name, _) { name.end_with?("lm_head") ? {group_size: 64, bits: 8} : true }
)
p MlxLm::Quantize.total_parameters(model)
p MlxLm::Quantize.bits_per_weight(model)
MlxLm::LoadUtils.save("./mixed", model, tokenizer, config)
```

The helper updates modules in place. Omitting the second positional argument preserves the earlier return style of a settings hash. Passing a configuration returns the model and a new configuration. A predicate returns `false` to leave a module dense, `true` for the defaults or a hash of parameters. With no predicate, eligible model-specific rules apply.

`ConvertUtils.mixed_quant_predicate_builder` supports `mixed_2_6`, `mixed_3_4`, `mixed_3_6` and `mixed_4_6`. Use `--quant-predicate` with the `convert` CLI and an affine format. Recipes require numbered blocks with down projections.

`Quantize.dequantize_model` expands supported linear, embedding, routed and multi-head projections. `total_parameters` counts logical weights once. `bits_per_weight` includes scales and other metadata in the byte count. For inference cache quantization, see [generation](generation-sampling.md).
