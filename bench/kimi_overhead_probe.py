"""Decompose the fixed cost of CPU/GPU split decode on one prepared Kimi prefix.

Timed rounds carry no instrumentation. Separate profile rounds record host stage
spans and GPU event times, both relative to a synchronized step start.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import time

import torch

from bench.kimi_sim_frozen import compare, restore_prefix, tensor_hash, tree_hashes
from bench.kimi_sim_profile import affinity_snapshot, load_model, sample
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector
from kvoffload.kimi_split import resolve_balance


GPU_TILE = 32768
CONTROL = 'gpu-only'
BALANCE_FIELDS = ('layer', 'cpu_tokens', 'gpu_tokens', 'balance_share', 'cpu_partition_ms',
                  'gpu_partition_ms', 'balance_gap_ms')


@dataclass(frozen=True)
class Case:
    name: str
    backend: str = 'split'
    share: float = 0.
    cpu_tile: int | None = None
    schedule: str = 'fixed'
    sync_after_mla: bool = False


CASES = (
    Case(CONTROL, 'absorbed'),
    Case('gpu-only-sync-after-mla', 'absorbed', sync_after_mla=True),
    *(Case(f'fixed-{share:g}', share=share, cpu_tile=4096)
      for share in (1/128, 1/64, 1/32, 1/16, 3/32, 1/8, 1/4)),
    Case('two-ended-c1024', cpu_tile=1024, schedule='two_ended'),
    Case('two-ended-c2048', cpu_tile=2048, schedule='two_ended'),
)


class Profile:
    """Host and GPU timelines measured from a synchronized step start."""
    def __init__(self):
        self.layers = []
        self.stages = []
        self.pending = []
        self.step = -1

    def start_step(self, step):
        torch.cuda.synchronize()
        self.step = step
        self.origin_ns = time.perf_counter_ns()
        self.origin = torch.cuda.Event(enable_timing=True)
        self.origin.record()

    def host_ms(self):
        return (time.perf_counter_ns() - self.origin_ns)/1e6

    def mark(self, layer, point):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.pending.append((self.step, layer, point, self.host_ms(), event))

    @contextmanager
    def stage(self, name, layer):
        start = self.host_ms()
        try:
            yield
        finally:
            self.stages.append(dict(step=self.step, layer=layer, name=name, start_ms=start,
                                    end_ms=self.host_ms()))

    def finish_step(self):
        torch.cuda.synchronize()
        for step, layer, point, host_ms, event in self.pending:
            self.layers.append(dict(step=step, layer=layer, point=point, host_ms=host_ms,
                                    gpu_ms=self.origin.elapsed_time(event)))
        self.pending.clear()


def synchronize_after(_module, _args, _output):
    torch.cuda.synchronize()


def install_hooks(model, adapter, case, profile):
    handles = []
    for index in adapter.originals:
        module = model.model.layers[index].self_attn
        if profile is not None:
            handles.append(module.register_forward_pre_hook(
                lambda _module, _args, index=index: profile.mark(index, 'entry')))
            handles.append(module.register_forward_hook(
                lambda _module, _args, _output, index=index: profile.mark(index, 'exit')))
        if case.sync_after_mla:
            handles.append(module.register_forward_hook(synchronize_after))
    return handles


def trajectory(model, adapter, restore, ids, n, case, steps, profile=None):
    cache = restore()
    adapter.decode_backend = case.backend
    adapter.split_cpu_share = case.share
    adapter.split_schedule = case.schedule
    adapter.split_execution = 'concurrent' if case.share or case.schedule == 'two_ended' else 'serial'
    adapter.decode_key_tile = GPU_TILE
    adapter.split_cpu_key_tile = case.cpu_tile
    adapter.split_observer = profile.stage if profile is not None else None
    handles = install_hooks(model, adapter, case, profile)
    timings, logits = [], []
    try:
        for step in range(steps):
            position = n + step
            if profile is not None:
                profile.start_step(step)

            def forward():
                logits.append(model(
                    ids[:, position:position+1], past_key_values=cache, use_cache=True,
                    position_ids=torch.tensor([[position]], device=ids.device), logits_to_keep=1,
                    attention_mask={'full_attention': None, 'linear_attention': None}).logits)

            timings.append(sample(forward))
            if profile is not None:
                profile.finish_step()
        balance = None
        if case.schedule == 'two_ended':
            balance = [{key: row[key] for key in BALANCE_FIELDS}
                       for row in map(resolve_balance, adapter.split_stats)]
        return torch.cat(logits, dim=1).cpu(), dict(
            samples=timings, total_ms=sum(sample['ms'] for sample in timings), balance=balance)
    finally:
        for handle in handles:
            handle.remove()
        adapter.split_observer = None
        adapter.split_schedule = 'fixed'


def measure(model, path, args, emit):
    snapshot = torch.load(path, weights_only=True)
    if snapshot['hashes'] != tree_hashes({k: v for k, v in snapshot.items() if k != 'hashes'}):
        raise ValueError('Prefix tensor hashes differ')
    n = snapshot['n']
    if n + args.steps > 1048576 or snapshot['ids'].shape[1] < n + args.steps:
        raise ValueError('Prefix does not cover the requested steps')
    index_rows = math.ceil((n + args.steps)/16)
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
    restore = lambda: restore_prefix(snapshot, model, adapter, selector)
    rng = random.Random(args.seed + n)
    outputs = {}
    try:
        for repeat in range(-1, args.repeats):
            order = list(CASES)
            rng.shuffle(order)
            emit('round_started', context_tokens=n, repeat=repeat, order=[c.name for c in order])
            for case in order:
                logits, measured = trajectory(model, adapter, restore, ids, n, case, args.steps)
                if not torch.isfinite(logits).all():
                    raise ValueError(f'Non-finite logits for {case.name}')
                outputs.setdefault(case.name, logits)
                emit('measurement', context_tokens=n, repeat=repeat, case=case.name,
                     logits_sha256=tensor_hash(logits), **measured)
        for case in CASES:
            result = compare(outputs[CONTROL], outputs[case.name])
            agree = (outputs[CONTROL].argmax(-1) == outputs[case.name].argmax(-1)).sum().item()
            emit('numerical_comparison', context_tokens=n, reference=CONTROL, candidate=case.name,
                 argmax_matches=agree, steps=args.steps, **result)
            if case.backend == 'absorbed' and not result['bit_equal']:
                raise ValueError(f'{case.name} changed GPU-only logits')
        for profile_round in range(args.profile_rounds):
            order = list(CASES)
            rng.shuffle(order)
            for case in order:
                profile = Profile()
                _, measured = trajectory(model, adapter, restore, ids, n, case, args.steps, profile)
                emit('stage_profile', context_tokens=n, round=profile_round, case=case.name,
                     total_ms=measured['total_ms'], layers=profile.layers, stages=profile.stages)
        emit('prefix_complete', context_tokens=n)
    finally:
        adapter.close()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--profile-rounds', type=int, default=2)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--seed', type=int, default=45122)
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1 or args.profile_rounds < 1 or args.threads != 6:
        parser.error('Expected positive counts and the six-thread team')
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

        emit('started', cases=[asdict(case) for case in CASES], steps=args.steps, repeats=args.repeats,
             profile_rounds=args.profile_rounds, threads=args.threads, seed=args.seed,
             torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name())
        try:
            model = load_model(args.model_dir, emit)
            measure(model, args.prefix, args, emit)
            emit('complete')
        except Exception as error:
            emit('failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
