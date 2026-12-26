"""Numerical references for two models with non-portable upstream dependencies."""

import importlib.util
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models import bitnet
from mlx_lm.models.cache import make_prompt_cache

# The optional hf_olmo package only registers the tokenizer. 0.32.2 exits
# on import if the package is missing. No model class or operation calls it.
if importlib.util.find_spec("hf_olmo") is None:
    with patch.dict(sys.modules, {"hf_olmo": ModuleType("hf_olmo")}):
        from mlx_lm.models import olmo
else:
    from mlx_lm.models import olmo


def init_model(module, config, checkpoint):
    mx.random.seed(19)
    model = module.Model(module.ModelArgs.from_dict(config))
    weights = []
    for name, value in tree_flatten(model.parameters()):
        if value.dtype == mx.uint8:
            # Each byte contains four independent ternary entries.
            value = mx.zeros(value.shape, dtype=mx.uint8)
            for _ in range(4):
                value = value * 4 + mx.random.randint(0, 3, value.shape, dtype=mx.uint8)
        elif name.endswith("weight_scale"):
            value = mx.random.uniform(0.05, 0.12, value.shape)
        else:
            value = value + mx.random.uniform(-0.04, 0.04, value.shape).astype(value.dtype)
        weights.append((name, value))
    model.load_weights(weights, strict=True)
    model.eval()
    model.save_weights(str(checkpoint))
    return model


def cpu_bitlinear(self, inputs, packed):
    # The upstream kernel is Metal-only. Evaluate its four output bands
    # with integer division and remainder for a CPU reference.
    powers = mx.array([1, 4, 16, 64], dtype=mx.int32)[:, None, None]
    weights = ((packed.astype(mx.int32)[None] // powers) % 4 - 1).reshape(-1, inputs.shape[-1])
    scale = 1 / self.weight_scale if self.invert_weight_scales else self.weight_scale
    return (inputs @ weights[: self.out_features].astype(inputs.dtype).T) * scale


def reference(directory, ids):
    configs = json.loads(Path(__file__).with_name("olmo_bitnet.json").read_text())
    tokens = mx.array(ids, dtype=mx.int32)
    results = {}
    for tied in (False, True):
        config = dict(configs["olmo"], weight_tying=tied)
        name = "olmo_tied" if tied else "olmo"
        model = init_model(olmo, config, Path(directory) / f"{name}.safetensors")
        # OLMo 0.32.2 adds the literal string "causal" to its scores on
        # multi-token prompts. Its own one-token path can score every prefix.
        cache = make_prompt_cache(model)
        steps = []
        for i in range(tokens.shape[1]):
            output = model(tokens[:, i : i + 1], cache=cache)
            steps.append(output[0] if tied else output)
        results[name] = mx.concatenate(steps, axis=1).tolist()

    use_metal = mx.metal.is_available() and mx.default_device() == mx.gpu
    with nullcontext() if use_metal else patch.object(bitnet.BitLinear, "execute_matmul_kernel", cpu_bitlinear):
        model = init_model(bitnet, configs["bitnet"], Path(directory) / "bitnet.safetensors")
        cache = make_prompt_cache(model)
        results["bitnet"] = [
            model(tokens).tolist(),
            model(tokens[:, :-1], cache=cache).tolist(),
            model(tokens[:, -1:], cache=cache).tolist(),
        ]
    return results
