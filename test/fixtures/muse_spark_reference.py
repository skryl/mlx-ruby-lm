"""Evaluate Muse Spark with the upstream reference math on systems without Metal."""

import json
import runpy
from pathlib import Path

import mlx.core as mx
from mlx_lm.models import muse_spark


def use_cpu_reference(kernels_path=None):
    # mlx-lm 0.32.2 invokes the custom kernels unconditionally. Its own
    # test_kernels.py gives the corresponding expressions for each operation.
    if kernels_path is None:
        kernels_path = Path(__file__).resolve().parents[2] / "mlx-lm/tests/test_kernels.py"
    refs = runpy.run_path(str(kernels_path))
    muse_spark.qk_norm = refs["_qk_norm_ref"]
    muse_spark.norm_add_norm = refs["_norm_add_norm_ref"]

    def qk_rope(x, *, offset, rope_base, **options):
        assert rope_base == 10000.0
        return [refs["_rope"](t, offset) for t in muse_spark.qk_norm(x, **options)]

    def gate(x, g, *, eps):
        norm = mx.fast.rms_norm(x.astype(mx.float32), None, eps)
        norm = norm.transpose(0, 2, 1, 3).reshape(g.shape)
        return (norm * mx.sigmoid(g.astype(mx.float32))).astype(x.dtype)

    def route(logits, bias, *, top_k, multiplier, score_eps, route_scale):
        scores = mx.sigmoid(logits * multiplier)
        indices = mx.argsort(-(scores + bias), axis=-1)[..., :top_k]
        weights = mx.take_along_axis(scores, indices, axis=-1)
        return indices, weights / (weights.sum(-1, keepdims=True) + score_eps) * route_scale

    def combine(experts, weights, *, norm_weight, eps):
        norm = mx.fast.rms_norm(norm_weight * experts, None, eps)
        return (norm * weights[..., None]).sum(-2).astype(experts.dtype)

    muse_spark.qk_norm_rope = qk_rope
    muse_spark.rms_norm_sigmoid_gate = gate
    muse_spark.expert_routing = route
    muse_spark.post_expert_norm_combine = combine


def reference(checkpoint):
    if not mx.metal.is_available():
        use_cpu_reference()
    mx.random.seed(519)
    config = json.loads(Path(__file__).with_name("expanded_architectures.json").read_text())["muse_spark"]
    model = muse_spark.Model(muse_spark.ModelArgs.from_dict(config))
    model.eval()
    # Avoid ties in top-k routing from the zero-initialized gate.
    for layer in model.layers:
        gate = layer.mlp.gate
        gate.weight = mx.random.uniform(-0.2, 0.2, gate.weight.shape)
    model.save_weights(checkpoint)
    image = mx.arange(3 * 8 * 12, dtype=mx.float32).reshape(3, 8, 12) / 256
    tokens = mx.array([[1] + [config["image_token_id"]] * 6 + [2]])
    cache = model.make_cache()
    encoded = model.encode_image(image)
    embeddings = model.embed_inputs(tokens, pixel_values=image)
    full = model(tokens, pixel_values=image)
    prefill = model(tokens[:, :-1], input_embeddings=embeddings[:, :-1], cache=cache)
    decode = model(tokens[:, -1:], cache=cache)
    return [x.tolist() for x in (encoded, embeddings, full, prefill, decode)]
