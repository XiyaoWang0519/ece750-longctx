"""Compare archived and contiguous-range Kimi decode in randomized paired rounds."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time

import torch

from bench.kimi_sim_frozen import compare, restore_prefix, tensor_hash, tree_hashes
from bench.kimi_sim_profile import affinity_snapshot, load_model, sample
from kvoffload import kimi_split as split
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector
from kvoffload.kimi_cpu_attention import (
    absorbed_partial, merge_partials, prepare_absorbed_query, project_latent_output,
)


@dataclass(frozen=True)
class Case:
    name: str
    backend: str
    share: float = 0.
    tile: int = 4096
    implementation: str = 'new'


CASES = (
    Case('existing-gpu-4096', 'absorbed'),
    Case('existing-gpu-32768', 'absorbed', tile=32768),
    Case('old-0pct', 'split', implementation='old'),
    Case('old-25pct', 'split', .25, implementation='old'),
    Case('range-only-0pct', 'split', implementation='range-only'),
    Case('new-0pct-4096', 'split'),
    Case('new-25pct-4096', 'split', .25),
    Case('new-0pct-32768', 'split', tile=32768),
    Case('new-25pct-32768', 'split', .25, 32768),
)
EXACT_PAIRS = (
    ('old-0pct', 'range-only-0pct'),
    ('existing-gpu-4096', 'new-0pct-4096'),
    ('existing-gpu-32768', 'new-0pct-32768'),
)
# The current mixed path uses online softmax, so it is not bit-equal to the original loop.
NUMERIC_PAIRS = EXACT_PAIRS + (
    ('old-25pct', 'new-25pct-4096'),
    ('new-0pct-4096', 'new-25pct-4096'),
    ('new-0pct-32768', 'new-25pct-32768'),
)


def load_legacy(path):
    spec = importlib.util.spec_from_file_location('kimi_original_split', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def legacy_split(*args, cpu_key_tile=None, **kwargs):
        # The archived signature predates separate CPU tiles, so an explicit value cannot apply.
        if cpu_key_tile is not None:
            raise ValueError('The archived split has no separate CPU key tile')
        return module.split_decode(*args, **kwargs)
    return legacy_split


def keep_original_math(module, query, storage, key_tile):
    """Use ranges with the original per-tile partial attention and LSE merge."""
    q_latent, q_shared = prepare_absorbed_query(module, query)
    device = q_latent.device
    q_position = torch.tensor([storage.length - 1], device=device)
    output = torch.zeros_like(q_latent, dtype=torch.float32)
    lse = torch.full(q_latent.shape[:-1], -torch.inf, dtype=torch.float32, device=device)
    for start in range(0, storage.length, key_tile):
        stop = min(storage.length, start + key_tile)
        part, part_lse = absorbed_partial(
            q_latent, q_shared, storage.latent[start:stop].to(device),
            storage.shared[start:stop].to(device), torch.arange(start, stop, device=device),
            q_position, module.scaling, key_tile=key_tile)
        output, lse = merge_partials(output, lse, part, part_lse)
    return project_latent_output(module, output, query.dtype)


def trajectory(model, adapter, selector, snapshot, ids, case, old_split, steps):
    original_split = split.split_decode
    original_absorbed = split.absorbed_decode
    if case.implementation == 'old':
        split.split_decode = old_split
    if case.implementation == 'range-only':
        split.absorbed_decode = keep_original_math
    try:
        cache = restore_prefix(snapshot, model, adapter, selector)
        adapter.decode_backend = case.backend
        adapter.split_cpu_share = case.share
        adapter.split_execution = 'concurrent' if case.share else 'serial'
        adapter.decode_key_tile = case.tile
        torch.cuda.reset_peak_memory_stats()
        timings = []
        logits = []
        n = snapshot['n']
        for step in range(steps):
            position = n + step

            def forward():
                logits.append(model(
                    ids[:, position:position+1], past_key_values=cache, use_cache=True,
                    position_ids=torch.tensor([[position]], device='cuda'), logits_to_keep=1,
                    attention_mask={'full_attention': None, 'linear_attention': None}).logits)

            timings.append(sample(forward))
        metrics = {k: sum(row[k] for row in adapter.split_stats)
                   for k in ('cpu_tokens', 'gpu_tokens', 'kv_h2d_bytes', 'query_d2h_bytes',
                             'partial_h2d_bytes')}
        measured = dict(samples=timings, total_ms=sum(s['ms'] for s in timings),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        split_metrics=metrics if case.backend == 'split' else None,
                        selector_metrics=dict(selector.metrics))
        return torch.cat(logits, dim=1).cpu(), measured
    finally:
        split.split_decode = original_split
        split.absorbed_decode = original_absorbed


def measure(model, path, old_split, args, emit):
    snapshot = torch.load(path, weights_only=True)
    if snapshot['hashes'] != tree_hashes({k: v for k, v in snapshot.items() if k != 'hashes'}):
        raise ValueError('Prefix tensor hashes differ')
    n = snapshot['n']
    if n + args.steps > 1048576 or snapshot['ids'].shape[1] < n + args.steps:
        raise ValueError('Prefix does not cover the requested steps')
    # Match the original decode benchmark's index capacity for this trajectory.
    index_rows = math.ceil((n + args.steps) / 16)
    for state in snapshot['selector'].values():
        for key in ('lo', 'hi'):
            state[key] = state[key][:index_rows].clone()
    emit('prefix_verified', name=path.name, context_tokens=n,
         token_tensor_sha256=snapshot['hashes']['/ids'])
    selector = CompactCapacityMicroBoundSelector(n + args.steps, fraction=1.)
    adapter = KimiCapacityOffload(model, n + args.steps, query_tile=256, key_tile=4096,
                                  decode_backend='split', selector=selector,
                                  split_worker_cpus=tuple(range(6, 6 + args.threads)))
    ids = snapshot['ids'].cuda()
    rng = random.Random(args.seed + n)
    try:
        for repeat in range(-1, args.repeats):
            order = list(CASES)
            rng.shuffle(order)
            emit('round_started', context_tokens=n, repeat=repeat, order=[c.name for c in order])
            outputs = {}
            for case in order:
                logits, measured = trajectory(model, adapter, selector, snapshot, ids, case,
                                              old_split, args.steps)
                if not torch.isfinite(logits).all():
                    raise ValueError(f'Non-finite logits for {case.name}')
                outputs[case.name] = logits
                emit('measurement', context_tokens=n, repeat=repeat, case=case.name,
                     logits_sha256=tensor_hash(logits), **measured)
            for a, b in NUMERIC_PAIRS:
                first, second = outputs[a], outputs[b]
                result = compare(first, second)
                agree = (first.argmax(dim=-1) == second.argmax(dim=-1)).sum().item()
                emit('numerical_comparison', context_tokens=n, repeat=repeat, reference=a,
                     candidate=b, argmax_matches=agree, steps=args.steps, **result)
                if (a, b) in EXACT_PAIRS and not result['bit_equal']:
                    raise ValueError(f'Identical arithmetic produced different logits for {a} and {b}')
        emit('prefix_complete', context_tokens=n)
    finally:
        adapter.close()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, nargs='+', required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--legacy-split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--seed', type=int, default=44104)
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1 or args.threads != 6:
        parser.error('Expected positive steps and repeats and the original six-thread team')
    if os.environ.get('OMP_WAIT_POLICY') != 'PASSIVE':
        parser.error('Set OMP_WAIT_POLICY=PASSIVE')
    for tid in affinity_snapshot():
        os.sched_setaffinity(int(tid), set(range(args.threads)))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.output.open('x') as log:
        def emit(event, **fields):
            log.write(json.dumps(dict(event=event, time=time.time(), **fields), allow_nan=False) + '\n')
            log.flush()

        emit('started', cases=[asdict(case) for case in CASES], steps=args.steps,
             repeats=args.repeats, threads=args.threads, seed=args.seed,
             legacy_split_sha256=hashlib.sha256(args.legacy_split.read_bytes()).hexdigest(),
             torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name())
        try:
            old_split = load_legacy(args.legacy_split)
            model = load_model(args.model_dir, emit)
            for path in args.prefix:
                measure(model, path, old_split, args, emit)
            emit('complete')
        except Exception as error:
            emit('failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
