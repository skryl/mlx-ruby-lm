import json
import platform
import sys
from pathlib import Path

import mlx.core as mx

path, name, device = sys.argv[1:]
target = mx.gpu if device == "gpu" else mx.cpu
mx.set_default_device(target)
assert mx.default_device() == target and (device != "gpu" or mx.metal.is_available())
from time import perf_counter

from mlx_lm import __version__, load
from mlx_lm.generate import generate_step

assert __version__ == "0.32.2" and mx.__version__ == "0.33.0"
model, _ = load(path)
prompt = mx.array(
    json.loads(Path(__file__).with_name("models.json").read_text())[name]["prompt"],
    mx.int32,
)
stream = mx.default_stream(target)
mx.eval(prompt)
mx.synchronize(stream)
print(
    json.dumps(
        {
            "ready": True,
            "lang": "Python",
            "language_version": platform.python_version(),
            "mlx": mx.__version__,
            "mlx_lm": __version__,
            "device": mx.device_info(target)["device_name"],
        }
    ),
    flush=True,
)
for line in sys.stdin:
    n = int(line)
    if not n:
        break
    tokens = []
    first = None
    start = perf_counter()
    for token, _ in generate_step(prompt, model, max_tokens=n + 1, stream=stream):
        if first is None:
            first = perf_counter()
        tokens.append(token)
    stop = perf_counter()
    mx.synchronize(stream)
    assert len(tokens) == n + 1
    print(
        json.dumps({"first_s": first - start, "decode_s": stop - first, "ids": tokens}),
        flush=True,
    )
