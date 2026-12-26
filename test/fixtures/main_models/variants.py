"""Small raw checkpoint variants for generate.py's pinned upstream models."""

import mlx.core as mx

VARIANTS = (
    "plamo3_yarn", "mistral_defaults", "mistral_medium", "minimax_m31", "glm_52",
    "ernie_bias", "cohere_scaled", "gemma_scaled", "mixtral_scaled",
    "phi_scaled", "stablelm_scaled", "starcoder2_scaled",
)


def fp8_projections(weights):
    raw = {}
    for key, value in weights.items():
        if "_proj.weight" not in key and key != "lm_head.weight":
            raw[key] = value
            continue
        # One E4M3 output scale per projection including the standalone head.
        scale = mx.random.uniform(0.01, 0.05, ())
        raw[key] = mx.to_fp8(value / scale)
        raw[key + "_scale_inv"] = scale
        raw[key.replace(".weight", ".activation_scale")] = scale
    return raw


def nvfp4_experts(weights):
    raw = dict(weights)
    moe = "model.language_model.layers.0.block_sparse_moe"
    for src, dst in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
        for i, expert in enumerate(raw.pop(f"{moe}.switch_mlp.{dst}.weight")):
            global_scale = mx.abs(expert).max().astype(mx.float32)
            q, s = mx.quantize(expert, 16, 4, mode="nvfp4", global_scale=global_scale)
            base = f"{moe}.experts.{i}.{src}"
            raw[f"{base}.weight_packed"] = q.view(mx.uint8)
            raw[f"{base}.weight_scale"] = s
            raw[f"{base}.weight_global_scale"] = 2688.0 / global_scale
            raw[f"{base}.input_global_scale"] = mx.array(1.0)
    return raw


def raw_weights(name, weights):
    if name == "mistral_medium":
        return fp8_projections(weights)
    if name == "minimax_m31":
        return nvfp4_experts(weights)
    if name == "ernie_bias":
        weights = dict(weights)
        key = "model.layers.0.mlp.e_score_correction_bias"
        weights.pop(key)
        weights[key.replace(".mlp.", ".mlp.moe_statics.")] = mx.array([[2., 1., 0., -1.]])
    return weights


def load_variant(model, name, checkpoint):
    weights = mx.load(str(checkpoint))
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
    if name == "minimax_m31":
        # Per-expert global scales in gather_qmm require Metal. As in the
        # upstream test, evaluate the CPU reference with dequantized experts.
        for k in [key for key in weights if key.endswith(".global_scale")]:
            base = k.removesuffix("global_scale")
            q, s, gs = weights[base + "weight"], weights.pop(base + "scales"), weights.pop(k)
            weights[base + "weight"] = mx.stack([
                mx.dequantize(a, b, mode="nvfp4", global_scale=g, dtype=mx.float32)
                for a, b, g in zip(q, s, gs)
            ])
    model.load_weights(list(weights.items()), strict=True)
