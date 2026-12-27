# Changelog

## 0.33.0.1

This revision requires the updated `mlx` gem in the 0.33 release line.
The native MLX version remains 0.33.0.

- Reuse fixed-shape inference graphs across all 130 text architectures.
  Changes to inputs and weights take effect on the next call. Training,
  custom layers and prompt caches retain their own execution paths.
- Reduce work in attention, expert routing, recurrent layers and generation.
  Share projection storage on compatible Metal decoders and append to
  existing key and value buffers.
- Keep whole-model Metal fusion optional. Set `MLX_LM_FUSE_INFERENCE=1`
  before loading the model to try it for long runs with stable shapes.
- Add paired Ruby and Python benchmarks for CPU and Metal, including
  generation with three trained checkpoints. See the
  [complete comparison](README.md#performance) for setup costs, per-model
  results and measurements against the 0.33.0 gems.

## 0.33.0

The Ruby binding target is MLX 0.33.0. Most Python reference tests use MLX LM 0.32.2. Four newer models and twelve additional checkpoint variants use fixtures pinned to bd0c171. The two packages have independent version numbers.

### Models and inference

- Add 20 architecture files, including Gemma 4, DeepSeek V4.1, Kimi K3, Muse Spark, MiniMax M3 VL, Mistral 4, GPT-J and Talkie. Resolve all 126 architecture keys and 12 configuration aliases from MLX LM 0.32.2.
- Add Apertus 1.5, Flint, LFM3 and Qwen4 Exp from Python main, bringing the registry to 130 architectures and 13 aliases. Accept case variants and interchangeable hyphens and underscores in model names.
- Support Mistral Medium FP8, Mistral configuration defaults, GLM 5.2 shared indexers, MiniMax M3.1 NVFP4, PLaMo3 YaRN, ERNIE expert routing bias and optional RoPE scaling in six existing decoders.
- Update dense, routed-expert and recurrent decoders, attention masks, RoPE scaling, gated delta updates, state-space layers, checkpoint transforms and pipeline splits.
- Support speculative decoding, input embeddings, streaming stop strings, per-prompt sampling, continuous batching, prompt reuse and generation statistics.
- Keep cache dtypes and nested cache types in safetensors. Read earlier Ruby cache files with `_meta_offsets`.
- Read mixed affine, MXFP4, MXFP8 and NVFP4 weights through native MLX. Save sharded checkpoints with an index. Support per-expert scales, AWQ repacking and mixed affine conversion recipes.
- Add streaming BPE and SentencePiece decoding, thinking markers, 14 tool-call formats and per-checkpoint chat templates.

### Applications

- Expose `MlxLm.load`, `MlxLm.convert`, `MlxLm.generate`, `MlxLm.stream_generate` and `MlxLm.batch_generate` alongside existing modules.
- Add CLI commands for caching prompts, converting weights, local fine-tuning, benchmarking and perplexity. Apply generation flags such as seed and repetition penalty.
- Add HTTP text completions alongside chat, stable IDs for streamed events, stop-string handling, token usage, tool-call parsing and optional log probabilities.
- Add quantized LoRA and DoRA, per-expert LoRA, adapter fusion and removal, local JSONL datasets, masked loss, gradient accumulation and checkpointed training.

### Migration

- See [installation](docs/installation.md) for source builds before RubyGems publication. The runtime requires Ruby 3.4 or newer, `mlx ~> 0.33.0`, `tokenizers ~> 0.6` and `webrick ~> 1.9`.
- `load_model` validates checkpoint keys and shapes by default. Use `strict: false` for intentional partial loads. Adapter overlays validate their own parameter names and shapes.
- Qwen3 Next, the Qwen3.5 family, OLMoE and other formerly delegated models use upstream parameter names and per-layer caches. Older wrapper-specific checkpoints may need conversion from the original weights.
- Phixtral and DBRX retain the original `Wqkv` checkpoint spelling. Plamo uses the nested `model.layers.layers` layout. Loading through `load_model` also accepts their previous Ruby key names.
- Each `tokenizer.detokenizer` call creates a fresh decoder. Keep one instance for each stream.
- Arbitrary checkpoint Jinja templates need Python 3 with Jinja2, or supply a Ruby callable. Network downloads are opt-in. Loading a model never imports checkpoint-provided Python architecture code.
