"""Isolate full-history position preparation on a local CPU."""
import argparse
import json
import math
from pathlib import Path
import platform
import random
import statistics
import time

import torch

from kvoffload.kimi_cpu_attention import partition_positions, select_token_positions, validate_partition
from kvoffload.kimi_split import _runs


def old_positions(length, share):
    # Start at the full list of selected block IDs, after selection scoring.
    positions = select_token_positions(length, range(math.ceil(length / 128)), 128)
    cpu, gpu = partition_positions(positions, share)
    validate_partition(positions, cpu, gpu)
    return (list(_runs(cpu)), list(_runs(gpu)))


def new_positions(length, share):
    count = math.floor(length * share)
    return (list(_runs(range(count))), list(_runs(range(count, length))))


def measure():
    torch.set_num_threads(1)
    rng = random.Random(44104)
    results = []
    for share in (0., .25):
        for step in range(1, 17):
            length = 524288 + step
            expected = old_positions(length, share)
            if new_positions(length, share) != expected:
                raise ValueError('Position ranges changed')
            samples = {'old_ms': [], 'range_ms': []}
            for _ in range(6):
                tests = [('old_ms', old_positions), ('range_ms', new_positions)]
                rng.shuffle(tests)
                for name, operation in tests:
                    start = time.perf_counter_ns()
                    actual = operation(length, share)
                    samples[name].append((time.perf_counter_ns() - start)/1e6)
                    if actual != expected:
                        raise ValueError('Position ranges changed')
            results.append(dict(length=length, cpu_share=share, **samples))
    summary = {str(share): {
        name: statistics.median(t for row in results if row['cpu_share'] == share for t in row[name])
        for name in ('old_ms', 'range_ms')
    } for share in (0., .25)}
    return dict(platform=platform.platform(), python=platform.python_version(),
                torch=torch.__version__, threads=1, seed=44104,
                scope='CPU position preparation for one layer; excludes selector scoring, KV transfers and model',
                summary=summary, samples=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x') as file:
        json.dump(measure(), file, indent=2, allow_nan=False)
        file.write('\n')
