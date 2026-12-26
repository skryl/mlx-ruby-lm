"""Regenerate small CPU checkpoints from the pinned post-0.32.2 MLX-LM tree.

With test requirements installed and the mlx-lm submodule fetched, run
    python3 test/fixtures/main_models/generate.py [lfm3 ...]
Only git archive reads the newer revision. The submodule stays at the release.
"""

import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from safetensors.numpy import save_file

SHA = "bd0c171d51c5791b9640688ae23b915cf3fdf4b5"
ROOT = Path(__file__).resolve().parent
MODELS = ("apertus1p5", "flint", "lfm3", "qwen4_exp")
TOKENS = [[1, 3, 5, 7, 2, 11, 13, 15], [2, 4, 6, 8, 10, 12, 14, 16]]


def inventory():
    from mlx_lm import models

    packages = Path(models.__file__).parent.glob("*/model.py")
    snapshot = {
        "source": SHA,
        "packages": sorted(path.parent.name for path in packages),
        "aliases": models.MODEL_REMAPPING,
        "overrides": [[*key, target] for key, target in models.MODEL_ARCHITECTURE_REMAPPING.items()],
    }
    (ROOT / "inventory.json").write_text(json.dumps(snapshot, indent=2) + "\n")


def capture(name):
    from mlx_lm.models.cache import make_prompt_cache

    python = importlib.import_module("mlx_lm.models." + name)
    config = json.loads((ROOT / f"{name}.json").read_text())
    mx.random.seed(19)
    model = python.Model(python.ModelArgs.from_dict(config))
    weights = {}
    for key, value in tree_flatten(model.parameters()):
        # Exercise initially uniform routers, projections and per-head gains.
        value = value + mx.random.uniform(-0.04, 0.04, value.shape).astype(value.dtype)
        weights[key] = np.asarray(value)
    checkpoint = ROOT / f"{name}.safetensors"
    save_file(weights, checkpoint)
    model.load_weights(str(checkpoint), strict=True)
    model.eval()
    tokens = mx.array(TOKENS, dtype=mx.int32)
    cache = make_prompt_cache(model)
    reference = {
        "upstream": SHA,
        "tokens": TOKENS,
        "full": model(tokens).tolist(),
        "prefill": model(tokens[:, :3], cache=cache).tolist(),
        "chunk": model(tokens[:, 3:-1], cache=cache).tolist(),
        "decode": model(tokens[:, -1:], cache=cache).tolist(),
    }
    path = ROOT / f"{name}.reference.json"
    path.write_text(json.dumps(reference, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"{name} checked {len(weights)} parameters, {checkpoint.stat().st_size} bytes")


if __name__ == "__main__":
    names = sys.argv[1:] or MODELS
    if not set(names).issubset(MODELS):
        raise SystemExit(f"Expected a subset of {MODELS}")
    if mx.__version__ != "0.33.0":
        raise SystemExit("Regenerate with MLX 0.33.0")
    os.environ["MLX_DISABLE_COMPILE"] = "1"
    mx.set_default_device(mx.cpu)
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.check_output(
            ["git", "-C", ROOT.parents[2] / "mlx-lm", "archive", SHA, "mlx_lm"]
        )
        subprocess.run(["tar", "-xf", "-", "-C", tmp], input=archive, check=True)
        sys.path.insert(0, tmp)
        inventory()
        for name in names:
            capture(name)
