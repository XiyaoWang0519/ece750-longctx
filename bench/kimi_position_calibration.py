"""Collect CPU-only training costs for full-history serial split decode."""
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import torch
from kvoffload import kimi_cpu_attention as cpu


@torch.inference_mode()
def measure_length(length):
    blocks = list(range((length + 127) // 128))
    before = time.perf_counter_ns()
    positions = cpu.select_token_positions(length, blocks, 128)
    cpu_positions, gpu_positions = cpu.partition_positions(positions, 0.)
    cpu.validate_partition(positions, cpu_positions, gpu_positions)
    elapsed = (time.perf_counter_ns() - before) / 1e6
    assert positions.numel() == length and gpu_positions.numel() == length
    return elapsed


def main():
    prefix = 2**20 - 32
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 2:
        raise ValueError("Start with two dedicated physical cores in the affinity mask")
    torch.set_num_interop_threads(1)
    rows = {}
    for threads in (1, 2):
        os.sched_setaffinity(0, affinity[:threads])
        torch.set_num_threads(threads)
        lengths = list(range(prefix + 1, prefix + 33))
        rng = random.Random(17493 + threads)
        samples = {n: [] for n in lengths}
        for rep in range(8):
            rng.shuffle(lengths)
            for n in lengths:
                elapsed = measure_length(n)
                if rep:
                    samples[n].append(elapsed)
        rows[str(threads)] = samples
    print(json.dumps(dict(dataset="train", prefix=prefix, hostname=platform.node(),
                          cpu_model=next(line.split(":")[1].strip() for line in
                              Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
                          torch_version=str(torch.__version__), affinity=affinity,
                          kernel_sha256=hashlib.sha256(Path(cpu.__file__).read_bytes()).hexdigest(),
                          samples_ms=rows), allow_nan=False))


if __name__ == "__main__":
    main()
