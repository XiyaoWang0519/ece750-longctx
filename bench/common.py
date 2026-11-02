"""Shared measurement helpers. Every benchmark writes one JSON line per run to results/results.jsonl,
so all five work streams produce numbers in the same format and can be compared directly."""
import datetime
import json
import os
import platform
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import torch

RESULTS = Path(os.environ.get("ECE750_RESULTS", Path(__file__).resolve().parent.parent / "results" / "results.jsonl"))


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=RESULTS.parent, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def machine_info():
    info = {"host": socket.gethostname(), "torch": torch.__version__, "python": platform.python_version(),
            "cpu_threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    return info


def write_result(record: dict, path: Path = RESULTS):
    """Append one run. Required keys by convention: bench, model, context, method."""
    record = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "user": os.environ.get("USER"),
              "git": git_rev(), **machine_info(), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=1))


class Timer:
    """Wall-clock section timer that synchronizes CUDA, so GPU work is attributed to the right section.
    Usage: t = Timer(); with t("fetch"): ...; t.summary() -> {"fetch_ms": mean, ...}"""

    def __init__(self):
        self.acc = {}

    @contextmanager
    def __call__(self, name):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.acc.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)

    def summary(self, skip_first=0):
        out = {}
        for k, v in self.acc.items():
            v = v[skip_first:] or v
            out[f"{k}_ms"] = sum(v) / len(v)
        return out


def peak_vram_gib():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
