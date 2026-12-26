# Fine-tuning adapters

[Documentation index](index.md)

## Prepare a local dataset

Create `train.jsonl`, optionally `valid.jsonl` and `test.jsonl`, in a directory such as `./data`. Use one JSON object per line and the same record format throughout a split. For prompt and completion pairs, a tiny training file might contain these records.

```jsonl
{"prompt":"A primary color is","completion":" blue."}
{"prompt":"Two plus three is","completion":" five."}
```

Plain `{"text":"…"}` and chat `{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}]}` records are also accepted. Chat records use the checkpoint's template. `--mask-prompt` restricts the loss to the completion or final assistant response and requires a chat or completion dataset.

## Train and evaluate

```bash
bundle exec mlx_lm lora --model ./model --data ./data --train --mask-prompt \
  --adapter-path ./adapter --num-layers 2 --rank 8 --scale 16 --dropout 0.05 \
  --batch-size 2 --iters 100 --learning-rate 0.0001 --grad-accumulation-steps 2 \
  --steps-per-report 10 --steps-per-save 50 --seed 42
```

Use a new output directory. The command saves `adapters.safetensors`, numbered checkpoints and `adapter_config.json`. Validation runs when `valid.jsonl` contains records. With a test split, evaluate the saved adapter and generate a sample.

```bash
bundle exec mlx_lm lora --model ./model --data ./data --test --mask-prompt \
  --adapter-path ./adapter --batch-size 2
bundle exec mlx_lm generate --model ./model --adapter-path ./adapter --prompt "Two plus three is"
```

`--fine-tune-type` accepts `lora`, `dora` or `full`. LoRA supports dense, quantized and routed projections. DoRA supports linear and embedding layers. DoRA raises an error for routed experts. Full tuning unfreezes parameters on the selected layers. Use a floating-point model for that mode. `--grad-checkpoint` trades extra computation for lower activation memory.

## Use the Ruby trainer

```ruby
require "mlx_lm"

model, tokenizer = MlxLm.load("./model")
train, valid, = MlxLm::Tuner.load_local_dataset("./data", tokenizer, mask_prompt: true)
model.freeze
params = {"rank" => 8, "scale" => 16.0, "keys" => ["self_attn.q_proj", "self_attn.v_proj"]}
MlxLm::Tuner.apply_lora_layers(model, num_layers: 2, config: params)
optimizer = MLX::Optimizers::Adam.new(learning_rate: 1e-4)
args = MlxLm::Tuner::TrainingArgs.new(
  iters: 100, batch_size: 2, grad_accumulation_steps: 2, grad_checkpoint: true,
  adapter_file: "./my-adapter/adapters.safetensors"
)
MlxLm::Tuner.train(model, optimizer, train, val_dataset: valid, args: args, seed: 42)
config = {"fine_tune_type" => "lora", "num_layers" => 2, "lora_parameters" => params}
MlxLm::Config.save(config, "./my-adapter/adapter_config.json")
```

Freeze the base model before installing adapters. Omit `keys` to adapt all eligible projections in the selected final layers. Explicit paths can also select embeddings and output heads. `scale` is the multiplier applied to the adapter update. When using the trainer directly, store the adapter configuration alongside its weights as shown above.

`Tuner.create_dataset` accepts Ruby records. `Tuner.evaluate` returns the mean token loss. `Tuner.build_schedule` accepts `step_decay`, `exponential_decay`, `cosine_decay` or `linear_schedule` with an optional warmup. Pass the schedule to an MLX optimizer. A `TrainingCallback` can consume training and validation reports.

## Remove or fuse updates

`MlxLm.load("./model", adapter_path: "./adapter")` validates adapter keys and tensor shapes. `MlxLm::Tuner.remove_lora_layers(model)` restores the underlying modules. `MlxLm::Tuner.fuse_adapters(model, dequantize: true)` merges the update into dense layers. Both operations modify the supplied model.

To save the merged checkpoint, use `convert` with the adapter path and a new destination.

```bash
bundle exec mlx_lm convert --model ./model --adapter-path ./adapter \
  --mlx-path ./fused --dequantize --dtype float16
```
