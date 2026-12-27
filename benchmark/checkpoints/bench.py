"""Alternate Ruby and Python generation on pinned public checkpoints."""

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import statistics as stats
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--models", type=Path, required=True)
p.add_argument("--device", choices=["cpu", "gpu"], required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--runs", type=int, default=6)
p.add_argument("--warmups", type=int, default=2)
p.add_argument("--decode", type=int, default=32)
p.add_argument("--only", nargs="*")
p.add_argument(
    "--profile", action="store_true", help="record one extra per-token pass after timing"
)
p.add_argument(
    "--bundle", action="store_true", help="use this checkout through Bundler"
)
opt = p.parse_args()
if opt.runs <= 0 or opt.runs % 2 or opt.warmups < 1 or opt.decode < 2:
    p.error(
        "use a positive even run count, at least one warmup and at least two decode steps"
    )
if not __debug__:
    p.error("verification requires assertions enabled")
opt.output.parent.mkdir(parents=True, exist_ok=True)
os.environ.update(
    MLX_DEFAULT_DEVICE=opt.device,
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    OMP_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
os.environ.pop("RUBYLIB", None)
os.environ.pop("PYTHONPATH", None)
models = json.loads((root / "models.json").read_text())
out = {
    "started_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    "device": opt.device,
    "runs_per_language": opt.runs,
    "warmup_runs": opt.warmups,
    "batch_size": 1,
    "decode_steps": opt.decode,
    "models": {},
}
if opt.only is not None and (not opt.only or set(opt.only) - set(models)):
    p.error("unknown or missing model name")


def read(worker):
    while True:
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError("Worker closed unexpectedly")
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            print("Notice:", line[:170], file=sys.stderr)


def profile(worker, expected):
    worker.stdin.write(f"{-opt.decode}\n")
    worker.stdin.flush()
    data = read(worker)
    assert data["ids"] == expected
    # The prompt takes one prefill and one sampling forward. Each emitted
    # token follows submission of the *next* forward. These are host-side
    # intervals, including any wait for the previous token, not device times.
    prefill, initial, *decode = data["forwards"]
    assert len(decode) == len(data["emissions"]) == len(expected)
    rows = []
    for (start, end), (ts, active, cache, collections) in zip(decode, data["emissions"]):
        assert start <= end <= ts
        rows.append(
            dict(
                emitted_ns=ts,
                model_ns=end - start,
                sample_submit_wait_ns=ts - end,
                active_bytes=active,
                cache_bytes=cache,
                cumulative_collections=collections,
            )
        )
    return dict(
        prefill_model_ns=prefill[1] - prefill[0],
        prefill_to_first_step_ns=initial[0] - prefill[1],
        first_step_model_ns=initial[1] - initial[0],
        first_step_to_lookahead_ns=decode[0][0] - initial[1],
        tokens=rows,
    )


@contextlib.contextmanager
def open_worker(runtime, path, name):
    cmd = (
        ["ruby", root / "runner.rb"]
        if runtime == "ruby"
        else [sys.executable, "-I", root / "runner.py"]
    )
    if runtime == "ruby" and opt.bundle:
        cmd = ["bundle", "exec"] + cmd
    w = subprocess.Popen(
        cmd + [path, name, opt.device],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        info = read(w)
        assert info["ready"]
        print(name, info, flush=True)
        yield w, info
    finally:
        if w.poll() is None:
            try:
                w.stdin.write("0\n")
                w.stdin.flush()
                w.wait(timeout=15)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                w.kill()
                w.wait()


for name, spec in models.items():
    if opt.only and name not in opt.only:
        continue
    path = (opt.models / name).resolve()
    for file, digest in spec["files"].items():
        with (path / file).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest, file
    section = out["models"][name] = {
        "model": spec["model"],
        "revision": spec["revision"],
        "prompt_length": len(spec["prompt"]),
        "workers": {},
        "samples": [],
    }
    assert len(spec["prompt"]) == 128
    with contextlib.ExitStack() as stack:
        workers = {}
        for lang in ["ruby", "python"]:
            workers[lang], section["workers"][lang] = stack.enter_context(
                open_worker(lang, path, name)
            )
        assert len({r["device"] for r in section["workers"].values()}) == 1
        for trial in range(-opt.warmups, opt.runs):
            order = ["ruby", "python"] if trial % 2 == 0 else ["python", "ruby"]
            for lang in order:
                w = workers[lang]
                w.stdin.write(str(opt.decode) + "\n")
                w.stdin.flush()
                resp = read(w)
                assert len(resp["ids"]) == opt.decode + 1
                row = dict(
                    lang=lang,
                    trial=trial,
                    first_ms=resp["first_s"] * 1000,
                    prompt_tps=128 / resp["first_s"],
                    decode_tps=opt.decode / resp["decode_s"],
                    **resp,
                )
                print(
                    name,
                    trial,
                    lang,
                    f"first {row['first_ms']:.1f} ms, prompt {row['prompt_tps']:.2f} tok/s, "
                    f"decode {row['decode_tps']:.2f} tok/s",
                    flush=True,
                )
                section["samples"].append(row)
                opt.output.write_text(json.dumps(out, indent=2) + "\n")
        section["identical_tokens"] = (
            len({tuple(x["ids"]) for x in section["samples"]}) == 1
        )
        section["medians"] = {
            lang: {
                metric: stats.median(
                    r[metric]
                    for r in section["samples"]
                    if r["trial"] >= 0 and r["lang"] == lang
                )
                for metric in ["prompt_tps", "decode_tps", "first_ms"]
            }
            for lang in workers
        }
        print(
            name, "match", section["identical_tokens"], section["medians"], flush=True
        )
        if opt.profile:
            section["profile"] = {
                lang: profile(worker, section["samples"][0]["ids"])
                for lang, worker in workers.items()
            }
    opt.output.write_text(json.dumps(out, indent=2) + "\n")
out["completed_utc"] = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
opt.output.write_text(json.dumps(out, indent=2) + "\n")

if any(not m["identical_tokens"] for m in out["models"].values()):
    raise SystemExit("Greedy token IDs differ between runtimes or repetitions")
