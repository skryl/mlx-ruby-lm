"""Download only the public, pinned checkpoint files and verify all hashes."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if not __debug__:
    raise SystemExit("File verification requires Python assertions to be enabled")

source = json.loads(Path(__file__).with_name("models.json").read_text())
target = Path(sys.argv[1])


def fetch(key):
    manifest = source[key]
    parent = target / key
    parent.mkdir(parents=True, exist_ok=True)
    for name, expected in manifest["files"].items():
        assert Path(name).name == name and name.endswith((".safetensors", ".json"))
        path = parent / name
        url = "https://huggingface.co/{}/resolve/{}/{}".format(
            manifest["model"], manifest["revision"], name
        )
        if not path.exists():
            temp = path.with_suffix(path.suffix + ".part")
            result = subprocess.run(
                [
                    "curl",
                    "--retry",
                    "3",
                    "--fail",
                    "--silent",
                    "--location",
                    "--proto",
                    "=https",
                    "--max-time",
                    "480",
                    "-o",
                    str(temp),
                    url,
                ],
                check=False,
            )
            if result.returncode:
                raise RuntimeError("Download failed: " + key + "/" + name)
            with temp.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == expected, name
            temp.replace(path)
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected, name
    print("Verified", manifest["model"], manifest["revision"], flush=True)


with ThreadPoolExecutor(3) as pool:
    list(pool.map(fetch, source))
