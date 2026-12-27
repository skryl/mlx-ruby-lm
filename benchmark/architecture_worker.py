"""Persistent Python peer for architectures.rb. No I/O inside the timing window."""

import gc
import importlib
import json
import os
import platform
import runpy
import sys
import time
import traceback
from itertools import cycle, islice
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

FIXTURES = Path(__file__).resolve().parents[1] / "test" / "fixtures"


def prism_weights(model, config):
    # Same signed 2-bit packing as test/parity/prism_hadamard_test.rb.
    weights = dict(tree_flatten(model.parameters()))
    for record in config["modules"]:
        prefix = "language_model." + record["path"] + "."
        rows, packed_width = weights[prefix + "weight"].shape
        width = packed_width * 16
        values = mx.random.uniform(-0.05, 0.05, (rows, width)).astype(mx.float16)
        for key, value in zip(("weight", "scales", "biases"), mx.quantize(values, 128, 2)):
            weights[prefix + key] = value
        weights[prefix + "signs"] = mx.where(mx.arange(width) % 3 == 0, 1.0, -1.0)
    return list(weights.items())


def checkpoint(config, path, source, development):
    """Generate one deterministic strict-load checkpoint for the two workers."""
    name = config["model_type"]
    cpu = mx.default_device() == mx.cpu
    notes = []
    if development:
        module = importlib.import_module("mlx_lm.models." + name)
        model = module.Model(module.ModelArgs.from_dict(config))
        path.write_bytes((FIXTURES / "main_models" / (name + ".safetensors")).read_bytes())
    elif name in ("bitnet", "olmo"):
        helpers = runpy.run_path(str(FIXTURES / "olmo_bitnet_reference.py"))
        if name == "bitnet" and cpu:
            helpers[name].BitLinear.execute_matmul_kernel = helpers["cpu_bitlinear"]
            notes.append("BitNet CPU unpack and matrix multiplication reference")
        if name == "olmo":
            notes.append("One token on both sides due to the Python 0.32.2 mask bug")
        model = helpers["init_model"](helpers[name], config, path)
    else:
        from mlx_lm.utils import _get_classes

        if name == "muse_spark" and cpu:
            helpers = runpy.run_path(str(FIXTURES / "muse_spark_reference.py"))
            helpers["use_cpu_reference"](source / "tests" / "test_kernels.py")
            notes.append("Muse Spark CPU formulas for the Metal-only kernels")
        cls, args = _get_classes(config)
        mx.random.seed(9 if name == "prism_hadamard_qwen35" else 19)
        model = cls(args.from_dict(config))
        if name == "prism_hadamard_qwen35":
            weights = prism_weights(model, config)
        else:
            # Perturb zero-initialized routing parameters as in model_parity_helpers.rb.
            weights = [
                (k, v + mx.random.uniform(-0.04, 0.04, v.shape).astype(v.dtype))
                for k, v in tree_flatten(model.parameters())
            ]
        model.load_weights(weights, strict=True)
        model.save_weights(str(path))

    model.load_weights(str(path), strict=True)
    model.eval()
    return model, notes


def error(actual, expected, dummy):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(
            f"logits {actual.shape} {actual.dtype} vs {expected.shape} {expected.dtype}"
        )
    x, y = (np.asarray(t.astype(mx.float32)) for t in (actual, expected))
    if dummy is not None:
        if not np.isneginf(x[..., dummy]).all() or not np.isneginf(y[..., dummy]).all():
            raise ValueError("Phi-3-small dummy tokens must have -inf logits")
        x, y = x.copy(), y.copy()
        x[..., dummy] = y[..., dummy] = 0
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite logits")
    return float(np.max(np.abs(x - y)))


class PythonForwards:
    def __init__(self, source, development):
        self.source = source
        self.development = development
        self.device = os.environ["MLX_DEFAULT_DEVICE"]
        device = mx.gpu if self.device == "gpu" else mx.cpu
        if self.device == "gpu" and not mx.metal.is_available():
            raise RuntimeError("Metal unavailable")
        if not mx.is_available(device):
            raise RuntimeError(f"MLX {self.device} unavailable")
        mx.set_default_device(device)
        if mx.default_device() != device or mx.arange(4, stream=device).sum().item() != 6:
            raise RuntimeError("MLX device check failed")

        sys.path.insert(0, str(source))
        import mlx_lm

        if Path(mlx_lm.__file__).resolve().parent != source / "mlx_lm":
            raise RuntimeError(f"Unexpected MLX LM import: {mlx_lm.__file__}")

    def prepare(self, request):
        self.model = self.last = self.expected = self.final_expected = self.batches = None
        gc.collect()
        config = request["config"]
        self.model, notes = checkpoint(
            config, Path(request["checkpoint"]), self.source, self.development
        )
        self.inputs = [mx.array([ids], dtype=mx.int32) for ids in request["prompts"]]
        mx.eval(*self.inputs)
        self.group_size = request["group_size"]
        self.batches = self.groups(request["calls"])
        start = time.perf_counter_ns()
        self.expected = [self.model(tokens) for tokens in self.inputs]
        mx.eval(*self.expected)
        elapsed = time.perf_counter_ns() - start
        output = self.expected[0]
        if output.ndim != 3 or output.shape[:2] != self.inputs[0].shape or output.shape[2] < 1:
            raise ValueError(f"Expected full-vocabulary logits, got {output.shape}")
        self.dummy = None
        if config["model_type"] == "phi3small":
            self.dummy = np.asarray(self.model._dummy_tokenizer_ids)
        self.last = self.expected
        # Retain the baseline for the prompts in the final timed group. This
        # catches accidental state reuse even if both loops make the same error.
        tail = range(request["calls"] - len(self.batches[-1]), request["calls"])
        self.final_expected = [self.expected[i % len(self.inputs)] for i in tail]
        return {
            "output_shape": output.shape,
            "dtype": str(output.dtype),
            "notes": notes,
            "initial_ns": elapsed,
        }

    def groups(self, count):
        inputs = list(islice(cycle(self.inputs), count))
        return [inputs[i : i + self.group_size] for i in range(0, count, self.group_size)]

    def measure(self, groups):
        model = self.model
        start = time.perf_counter_ns()
        for group in groups:
            outputs = [model(tokens) for tokens in group]
            mx.eval(*outputs)
        elapsed = time.perf_counter_ns() - start
        self.last = outputs
        return {"elapsed_ns": elapsed}

    def profile(self):
        # Keep instrumentation and the initial collection out of paired rounds.
        gc.collect()
        mx.reset_peak_memory()
        start_bytes = mx.get_active_memory()
        before = sum(g["collections"] for g in gc.get_stats())
        graph = evaluation = 0
        for group in self.batches:
            start = time.perf_counter_ns()
            outputs = [self.model(tokens) for tokens in group]
            built = time.perf_counter_ns()
            mx.eval(*outputs)
            graph += built - start
            evaluation += time.perf_counter_ns() - built
        return {
            "graph_ns": graph,
            "eval_ns": evaluation,
            "start_bytes": start_bytes,
            "end_bytes": mx.get_active_memory(),
            "peak_bytes": mx.get_peak_memory(),
            "collections": sum(g["collections"] for g in gc.get_stats()) - before,
        }

    def check(self, request):
        ruby = mx.load(request["logits"])
        if len(ruby) != len(self.last):
            raise ValueError("different numbers of output tensors")
        max_error = 0.0
        for i, expected in enumerate(self.last):
            max_error = max(max_error, error(ruby[str(i)], expected, self.dummy))
            if self.last is not self.expected:
                baseline = self.final_expected[i]
                max_error = max(
                    max_error,
                    error(expected, baseline, self.dummy),
                    error(ruby[str(i)], baseline, self.dummy),
                )
        if max_error > request["atol"]:
            raise ValueError(f"max absolute logit error {max_error} > {request['atol']}")
        return {"max_abs_error": max_error}

    def execute(self, request):
        op = request["op"]
        if op == "info":
            library = os.environ.get("BENCHMARK_MLX_LIBRARY")
            if library:
                maps = Path("/proc/self/maps").read_text().splitlines()
                if str(Path(library).resolve()) not in {line.split()[-1] for line in maps}:
                    raise RuntimeError("Python is using a different MLX binary")
            return {
                "python": platform.python_version(),
                "mlx": mx.__version__,
                "device": self.device,
                "device_info": mx.device_info(),
                "executable": sys.executable,
                "library": library,
            }
        if op == "prepare":
            return self.prepare(request)
        if op == "check":
            return self.check(request)
        if op == "warmup":
            return self.measure(self.groups(request["warmup"]))
        if op == "measure":
            return self.measure(self.batches)
        if op == "profile":
            return self.profile()
        raise ValueError(f"unknown request {op}")


if __name__ == "__main__":
    channel, sys.stdout = sys.stdout, sys.stderr
    worker = PythonForwards(Path(sys.argv[1]).resolve(), sys.argv[2] == "development")
    for line in sys.stdin:
        try:
            reply = worker.execute(json.loads(line))
        except Exception as exc:
            traceback.print_exc()
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(reply, allow_nan=False), file=channel, flush=True)
