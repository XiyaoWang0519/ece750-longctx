"""Measure CPU MLA kernels at Kimi's dimensions, without using the GPU.

Every configuration decodes the same BF16 history with one query, on the same
persistent pinned worker that split decode uses. Rounds are randomized, so slow
drift of the machine does not favor one configuration.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import random
import statistics
import time

import torch

from kvoffload.kimi_native import DEFAULT_CHUNK, build_kernel
from kvoffload.kimi_split import SplitCPUWorker


HEADS, RANK, SHARED = 32, 512, 64
SCALE = 192 ** -.5
# CPUs 6-11 form one L3 domain. A wider team adds 1-5 and leaves CPU 0 to the host.
CPU_ORDER = (6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5)


def team(threads):
    if not hasattr(os, 'sched_getaffinity') or not set(CPU_ORDER) <= os.sched_getaffinity(0):
        return None
    return CPU_ORDER[:threads]


def configurations(max_threads):
    rows = [dict(name=f'torch-t{t}', kernel='torch', threads=t, chunk=None)
            for t in (1, 2, 4, 6) if t <= max_threads]
    rows += [dict(name=f'native-t{t}-c{DEFAULT_CHUNK}', kernel='native', threads=t, chunk=DEFAULT_CHUNK)
             for t in (1, 2, 4, 6, 8, 11) if t <= max_threads]
    if max_threads >= 6:
        rows += [dict(name=f'native-t6-c{chunk}', kernel='native', threads=6, chunk=chunk)
                 for chunk in (32, 128, 256, 512)]
    return rows


def decode(worker, ql, qs, latent, shared, claim):
    def operation():
        threads = torch.get_num_threads()
        began = time.perf_counter_ns()
        state = worker.softmax(ql, qs, SCALE)
        for start in range(0, latent.shape[0], claim):
            state.update(latent[start:start + claim], shared[start:start + claim])
        output, lse = state.finish()
        return (time.perf_counter_ns() - began)/1e6, output, lse, threads
    return worker.submit(operation).result()


def check_round(row, seen_threads, output, lse, references):
    """Fail on a wrong PyTorch thread count or a native result that differs in any round."""
    expected = 1 if row['kernel'] == 'native' else row['threads']
    if seen_threads != expected:
        raise ValueError(f"{row['name']} ran with {seen_threads} PyTorch threads, expected {expected}")
    if row['kernel'] == 'native':
        reference = references.setdefault(row['chunk'], (output, lse))
        if not torch.equal(output, reference[0]) or not torch.equal(lse, reference[1]):
            raise ValueError(f"{row['name']} changed the native result")


def summarize(rows, times, outputs, tokens):
    base_output, base_lse = outputs[rows[0]['name']]
    cases = {}
    for row in rows:
        ms = statistics.median(times[row['name']])
        output, lse = outputs[row['name']]
        cases[row['name']] = dict(row, median_ms=ms, tokens_per_us=tokens/ms/1e3,
                                  relative_l2_vs_torch=float((output - base_output).norm()/base_output.norm()),
                                  max_lse_difference=float((lse - base_lse).abs().max()))
    same_chunk = [row['name'] for row in rows if row['kernel'] == 'native' and row['chunk'] == DEFAULT_CHUNK]
    identical = {name: torch.equal(outputs[name][0], outputs[same_chunk[0]][0])
                 and torch.equal(outputs[name][1], outputs[same_chunk[0]][1]) for name in same_chunk}
    return cases, identical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=131072)
    parser.add_argument('--claim', type=int, default=2048)
    parser.add_argument('--repeats', type=int, default=15)
    parser.add_argument('--max-threads', type=int, default=11)
    parser.add_argument('--seed', type=int, default=45122)
    args = parser.parse_args()
    if args.tokens < args.claim or args.claim < 1 or args.repeats < 1 or not 1 <= args.max_threads <= 11:
        parser.error('Expected positive sizes, at most 11 threads and one claim of history')
    generator = torch.Generator().manual_seed(args.seed)
    latent = torch.randn(args.tokens, RANK, generator=generator).bfloat16()
    shared = torch.randn(args.tokens, SHARED, generator=generator).bfloat16()
    ql = torch.randn(HEADS, 1, RANK, generator=generator)*.25
    qs = torch.randn(HEADS, 1, SHARED, generator=generator)*.25
    rows = configurations(args.max_threads)
    rng = random.Random(args.seed)
    workers, times, outputs, references = {}, {row['name']: [] for row in rows}, {}, {}
    with args.output.open('x') as log:
        def emit(event, **fields):
            log.write(json.dumps(dict(event=event, time=time.time(), **fields), allow_nan=False) + '\n')
            log.flush()

        emit('started', tokens=args.tokens, claim=args.claim, repeats=args.repeats, heads=HEADS,
             rank=RANK, shared=SHARED, torch=torch.__version__, machine=platform.machine(),
             library=build_kernel().name, wait_policy=os.environ.get('OMP_WAIT_POLICY'),
             configurations=rows)
        try:
            for row in rows:
                workers[row['name']] = SplitCPUWorker(team(row['threads']), row['threads'],
                                                      native=row['kernel'] == 'native', chunk=row['chunk'])
            for repeat in range(-1, args.repeats):
                order = list(rows)
                rng.shuffle(order)
                for row in order:
                    ms, output, lse, seen = decode(workers[row['name']], ql, qs, latent, shared, args.claim)
                    check_round(row, seen, output, lse, references)
                    outputs.setdefault(row['name'], (output, lse))
                    if repeat >= 0:
                        times[row['name']].append(ms)
                        emit('measurement', repeat=repeat, case=row['name'], ms=ms, torch_threads=seen)
            for row in rows:
                if row['kernel'] == 'native':
                    kernel = workers[row['name']].kernel
                    kernel.set_profile(True)
                    ms, *_ = decode(workers[row['name']], ql, qs, latent, shared, args.claim)
                    emit('profile', case=row['name'], ms=ms, **kernel.read_profile())
                    kernel.set_profile(False)
            cases, identical = summarize(rows, times, outputs, args.tokens)
            emit('summary', cases=cases, identical_across_threads=identical)
            if not all(identical.values()):
                raise ValueError('Native results differ across thread counts')
            emit('complete')
        except Exception as error:
            emit('failed', error=repr(error))
            raise
        finally:
            for worker in workers.values():
                worker.close()


if __name__ == '__main__':
    main()
