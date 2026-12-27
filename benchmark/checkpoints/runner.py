import gc
import json
import os
import platform
import sys
from pathlib import Path

import mlx.core as mx

path, name, device = sys.argv[1:]
target = mx.gpu if device == "gpu" else mx.cpu
mx.set_default_device(target)
assert mx.default_device() == target and (device != "gpu" or mx.metal.is_available())
from time import perf_counter, perf_counter_ns

from mlx_lm import __version__, load
from mlx_lm.generate import generate_step

assert __version__ == "0.32.2" and mx.__version__ == "0.33.0"
if library := os.getenv("BENCHMARK_MLX_LIBRARY"):
    mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()}
    if str(Path(library).resolve()) not in mapped:
        raise RuntimeError("Unexpected Python MLX runtime")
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

def profile(steps):
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    forwards, emissions, ids = [], [], []
    start = perf_counter_ns()

    def measured(*args, **kwargs):
        entered = perf_counter_ns() - start
        result = model(*args, **kwargs)
        forwards.append([entered, perf_counter_ns() - start])
        return result

    generation = generate_step(
        prompt, measured, prompt_cache=cache, max_tokens=steps + 1, stream=stream
    )
    for token, _ in generation:
        emissions.append(
            [
                perf_counter_ns() - start,
                mx.get_active_memory(),
                mx.get_cache_memory(),
                sum(g["collections"] for g in gc.get_stats()),
            ]
        )
        ids.append(token)
    mx.synchronize(stream)
    return dict(forwards=forwards, emissions=emissions, ids=ids)


for line in sys.stdin:
    n = int(line)
    if not n:
        break
    if n < 0:
        print(json.dumps(profile(-n)), flush=True)
        continue
    tokens = []
    first = None
    mx.reset_peak_memory()
    active = mx.get_active_memory()
    before = sum(g["collections"] for g in gc.get_stats())
    start = perf_counter()
    for token, _ in generate_step(prompt, model, max_tokens=n + 1, stream=stream):
        if first is None:
            first = perf_counter()
        tokens.append(token)
    stop = perf_counter()
    mx.synchronize(stream)
    assert len(tokens) == n + 1
    print(
        json.dumps(
            {
                "first_s": first - start,
                "decode_s": stop - first,
                "ids": tokens,
                "start_bytes": active,
                "end_bytes": mx.get_active_memory(),
                "peak_bytes": mx.get_peak_memory(),
                "cache_bytes": mx.get_cache_memory(),
                "collections": sum(g["collections"] for g in gc.get_stats()) - before,
            }
        ),
        flush=True,
    )
