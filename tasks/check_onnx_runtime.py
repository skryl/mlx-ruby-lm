"""Compare tiny MLX Ruby exports with ONNX Runtime's CPU provider."""

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

LEVELS = {
    "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "enabled": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def check(path, reference, level):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.graph_optimization_level = level
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    (tokens,) = session.get_inputs()
    dtype = {"tensor(int32)": np.int32, "tensor(int64)": np.int64}[tokens.type]
    inputs = {tokens.name: np.asarray(reference["input"], dtype=dtype)}
    (actual,) = session.run(None, inputs)
    expected = np.asarray(reference["output"], dtype=np.float32)
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Non-finite logits")
    np.testing.assert_equal(actual.shape, expected.shape)
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    return float(np.abs(expected - actual).max())


def main(root, names):
    maxima = dict.fromkeys(LEVELS, 0.0)
    for name in names:
        model = root / f"{name}.onnx"
        reference = json.loads((root / f"{name}.json").read_text())
        onnx.checker.check_model(str(model), full_check=True)
        for label, level in LEVELS.items():
            try:
                error = check(model, reference, level)
            except Exception as exc:
                raise RuntimeError(f"{name}, optimizations {label}: {exc}") from exc
            maxima[label] = max(maxima[label], error)
    print(f"{len(names)} models passed ONNX validation and CPU logit comparisons")
    for label, value in maxima.items():
        print(f"Maximum absolute error with optimizations {label}: {value:.6g}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
