"""Decompose the fixed cost of CPU/GPU split decode on one prepared Kimi prefix.

Timed rounds carry no instrumentation. Separate profile rounds record host stage
spans and GPU event times, both relative to a synchronized step start.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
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
from kvoffload.kimi_latent import set_copier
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
    async_merge: bool = False
    matches: str | None = None  # A case whose logits this one must equal bit for bit.
    cpu_kernel: str = 'torch'
    cpu_threads: int | None = None  # Native team size; None keeps the six-thread default.
    cpu_chunk: int | None = None
    host_cpus: int | None = None  # When set, host threads are confined to this many CPUs.
    gpu_tile: int | None = None  # Overrides GPU_TILE, to regroup the same FP32 sums.
    fraction: float = 1.  # Share of history blocks kept by retrieval. 0.1 is fine10.
    batch_spans: bool = False  # The CPU team takes each claim's runs in one native call.
    copy_threads: int | None = None  # Native team that packs selected runs for the GPU.


CASES = (
    Case(CONTROL, 'absorbed'),
    Case('gpu-only-sync-after-mla', 'absorbed', sync_after_mla=True),
    *(Case(f'fixed-{share:g}', share=share, cpu_tile=4096)
      for share in (1/128, 1/64, 1/32, 1/16, 3/32, 1/8, 1/4)),
    Case('two-ended-c1024', cpu_tile=1024, schedule='two_ended'),
    Case('two-ended-c2048', cpu_tile=2048, schedule='two_ended'),
)
# Each asynchronous merge is paired with the blocking path it replaces.
MERGE_CASES = (
    Case(CONTROL, 'absorbed'),
    Case('fixed-1/128', share=1/128, cpu_tile=4096),
    Case('fixed-1/128-async', share=1/128, cpu_tile=4096, async_merge=True, matches='fixed-1/128'),
    Case('fixed-3/32', share=3/32, cpu_tile=4096),
    Case('fixed-3/32-async', share=3/32, cpu_tile=4096, async_merge=True, matches='fixed-3/32'),
    Case('two-ended-c2048', cpu_tile=2048, schedule='two_ended'),
    Case('two-ended-c2048-async', cpu_tile=2048, schedule='two_ended', async_merge=True),
    Case('paced-c2048', cpu_tile=2048, schedule='two_ended_paced'),
    Case('paced-c2048-async', cpu_tile=2048, schedule='two_ended_paced', async_merge=True),
)
# At 1M, the near-zero share is dropped: it only isolated the fixed cost at 512K.
LONG_MERGE_CASES = tuple(case for case in MERGE_CASES if '1/128' not in case.name)
# Each native path is paired with the PyTorch CPU kernel on the same schedule.
NATIVE_CASES = (
    Case(CONTROL, 'absorbed'),
    Case('two-ended-c2048-async', cpu_tile=2048, schedule='two_ended', async_merge=True),
    Case('paced-c2048-async', cpu_tile=2048, schedule='two_ended_paced', async_merge=True),
    Case('native-two-ended-c2048-async', cpu_tile=2048, schedule='two_ended', async_merge=True,
         cpu_kernel='native'),
    Case('native-paced-c2048-async', cpu_tile=2048, schedule='two_ended_paced', async_merge=True,
         cpu_kernel='native'),
)
# Larger teams take the second CCD first, then every core except the host thread's CPU 0.
NATIVE_CPUS = (6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5)
NATIVE_TEAM_CASES = (
    Case(CONTROL, 'absorbed'),
    *(Case(f'native-t{threads}-c{chunk}-async', cpu_tile=2048, schedule='two_ended', async_merge=True,
           cpu_kernel='native', cpu_threads=threads, cpu_chunk=chunk)
      for threads, chunk in ((6, 128), (6, 64), (8, 64), (11, 64), (11, 128))),
)
# Teams grow downward from CPU 5, so the host's low CPUs are never shared with them.
DISJOINT_CPUS = (6, 7, 8, 9, 10, 11, 5, 4, 3, 2, 1)
NATIVE_HOST_CASES = (
    Case(CONTROL, 'absorbed', host_cpus=6),
    Case('gpu-only-h2', 'absorbed', host_cpus=2),
    *(Case(f'native-t{threads}-c64-h{host}-async', cpu_tile=2048, schedule='two_ended', async_merge=True,
           cpu_kernel='native', cpu_threads=threads, cpu_chunk=64, host_cpus=host)
      for threads, host in ((6, 6), (6, 2), (8, 4), (10, 2), (11, 1))),
)
# GPU-only paths that differ only in how the same sum is tiled. Their distance from the control
# shows how far rounding alone moves the logits, next to the split path's distance.
ROUNDING_CASES = (
    Case(CONTROL, 'absorbed'),
    Case('gpu-only-tile16k', 'absorbed', gpu_tile=16384),
    Case('gpu-only-tile64k', 'absorbed', gpu_tile=65536),
    Case('native-t6-c64-async', cpu_tile=2048, schedule='two_ended', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64),
)
# Fine10 keeps about 10% of history, so GPU tiles must shrink or the GPU claims it all at once.
RETRIEVAL_CASES = (
    Case(CONTROL, 'absorbed'),
    Case('gpu-only-tile16k', 'absorbed', gpu_tile=16384),
    Case('native-full-c2048', cpu_tile=2048, schedule='two_ended', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64),
    Case('fine10-gpu', 'selected', fraction=.1),
    Case('fine10-gpu-tile16k', 'selected', fraction=.1, gpu_tile=16384),
    Case('fine10-gpu-tile4k', 'selected', fraction=.1, gpu_tile=4096),
    Case('fine10-native-t4k-c1024', cpu_tile=1024, schedule='two_ended', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64, gpu_tile=4096, fraction=.1),
    Case('fine10-native-paced-t16k-c1024', cpu_tile=1024, schedule='two_ended_paced', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64, gpu_tile=16384, fraction=.1),
)
# A GPU-only path has no CPU team, so its fair baseline may give the host every core.
HOST_BASELINE_CASES = (
    Case(CONTROL, 'absorbed', host_cpus=6),
    *(Case(f'gpu-only{"-tile16k" if tile else ""}-h{host}', 'absorbed', gpu_tile=tile, host_cpus=host)
      for host in (6, 12, 24) for tile in (None, 16384) if tile or host != 6),
    *(Case(f'fine10-gpu{"-tile16k" if tile else ""}-h{host}', 'selected', fraction=.1, gpu_tile=tile,
           host_cpus=host) for host in (6, 12, 24) for tile in (None, 16384)),
    *(replace(case, host_cpus=6) for case in RETRIEVAL_CASES if case.schedule != 'fixed'),
)
# Fine10 GPU-only slowed above six host CPUs, so this set searches below six.
FINE10_HOST_CASES = (
    Case(CONTROL, 'absorbed', host_cpus=6),
    *(Case(f'fine10-gpu{"-tile16k" if tile else ""}-h{host}', 'selected', fraction=.1, gpu_tile=tile,
           host_cpus=host) for host in (1, 2, 3, 4, 6) for tile in (None, 16384)),
    *(replace(case, host_cpus=6) for case in RETRIEVAL_CASES if case.fraction < 1 and case.schedule != 'fixed'),
)
# Every candidate in one job, because fine10 timing moved by about 20% between jobs.
FINAL_CASES = (
    Case(CONTROL, 'absorbed', host_cpus=6),
    *(Case(f'gpu-only{"-tile16k" if tile else ""}-h{host}', 'absorbed', gpu_tile=tile, host_cpus=host)
      for host, tile in ((4, 16384), (6, 16384), (12, 16384), (24, None), (24, 16384))),
    *(Case(f'native-full-h{host}', cpu_tile=2048, schedule='two_ended', async_merge=True,
           cpu_kernel='native', cpu_threads=6, cpu_chunk=64, host_cpus=host) for host in (4, 6)),
    *(Case(f'fine10-gpu{"-tile16k" if tile else ""}-h{host}', 'selected', fraction=.1, gpu_tile=tile,
           host_cpus=host) for host in (1, 2, 4, 6) for tile in (None, 16384)),
    *(replace(case, name=f'{case.name}-h{host}', host_cpus=host) for case in RETRIEVAL_CASES
      if case.fraction < 1 and case.schedule != 'fixed' for host in (1, 2, 4, 6)),
)
# Where fine10 GPU-only time goes. `fine10-runs-gpu` is GPU-only fine10 without the one-shot
# staging gather: it streams the selected runs tile by tile, as the split's GPU side does.
STAGE_CASES = (
    Case(CONTROL, 'absorbed', host_cpus=6),
    Case('gpu-only-h24', 'absorbed', host_cpus=24),
    Case('gpu-only-tile16k-h24', 'absorbed', gpu_tile=16384, host_cpus=24),
    Case('native-full-h6', cpu_tile=2048, schedule='two_ended', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64, host_cpus=6),
    *(Case(f'fine10-gpu{"-tile16k" if tile else ""}-h{host}', 'selected', fraction=.1, gpu_tile=tile,
           host_cpus=host) for host, tile in ((4, None), (4, 16384), (6, 16384))),
    *(Case(f'fine10-runs-gpu{"-tile16k" if tile else ""}-h{host}', fraction=.1, gpu_tile=tile,
           host_cpus=host) for host, tile in ((4, None), (4, 16384), (6, 16384))),
    *(replace(case, name=f'{case.name}-h{host}', host_cpus=host) for case in RETRIEVAL_CASES
      if case.schedule == 'two_ended_paced' for host in (4, 6)),
)
# The two fine10 optimizations, each next to the path it changes. Copy teams run on the host
# CPUs, so every copy case gives the host as many CPUs as it has copy threads.
PACED = next(case for case in RETRIEVAL_CASES if case.schedule == 'two_ended_paced')
OPTIMIZED_CASES = (
    Case(CONTROL, 'absorbed', host_cpus=6),
    Case('native-full-h6', cpu_tile=2048, schedule='two_ended', async_merge=True,
         cpu_kernel='native', cpu_threads=6, cpu_chunk=64, host_cpus=6),
    *(Case(f'fine10-gpu-tile16k-h{host}', 'selected', fraction=.1, gpu_tile=16384, host_cpus=host)
      for host in (1, 4)),
    *(Case(f'fine10-gpu-tile16k-h{host}-copy{host}', 'selected', fraction=.1, gpu_tile=16384,
           host_cpus=host, copy_threads=host) for host in (2, 4, 6)),
    Case('fine10-runs-gpu-tile16k-h4', fraction=.1, gpu_tile=16384, host_cpus=4),
    Case('fine10-runs-gpu-tile16k-h4-copy4', fraction=.1, gpu_tile=16384, host_cpus=4, copy_threads=4),
    *(replace(PACED, name=f'{PACED.name}-h{host}', host_cpus=host) for host in (1, 4)),
    replace(PACED, name=f'{PACED.name}-h1-spans', host_cpus=1, batch_spans=True),
    replace(PACED, name=f'{PACED.name}-h4-spans', host_cpus=4, batch_spans=True),
    replace(PACED, name=f'{PACED.name}-h4-copy4', host_cpus=4, copy_threads=4),
    *(replace(PACED, name=f'{PACED.name}-h{host}-spans-copy{host}', host_cpus=host, batch_spans=True,
              copy_threads=host) for host in (2, 4, 6)),
    replace(PACED, name='fine10-native-paced-t16k-c2048-h4-spans-copy4', cpu_tile=2048, host_cpus=4,
            batch_spans=True, copy_threads=4),
)
CASE_SETS = dict(overhead=CASES, merge=MERGE_CASES, merge_long=LONG_MERGE_CASES, native=NATIVE_CASES,
                 native_teams=NATIVE_TEAM_CASES, native_hosts=NATIVE_HOST_CASES, rounding=ROUNDING_CASES,
                 retrieval=RETRIEVAL_CASES, host_baseline=HOST_BASELINE_CASES,
                 fine10_hosts=FINE10_HOST_CASES, final_matrix=FINAL_CASES,
                 fine10_stages=STAGE_CASES, fine10_optimized=OPTIMIZED_CASES)


# The CPU numbers above are logical slots laid out for nebula20. KIMI_CPU_MAP, a
# comma-separated list, maps slot i to a machine CPU on other hosts; unset is identity.
CPU_MAP = tuple(int(c) for c in os.environ['KIMI_CPU_MAP'].split(',')) if os.environ.get('KIMI_CPU_MAP') else None


def cpu_id(slot):
    return CPU_MAP[slot] if CPU_MAP else slot


def team_cpus(case):
    return tuple(cpu_id(c) for c in (DISJOINT_CPUS if case.host_cpus else NATIVE_CPUS)[:case.cpu_threads])


def pin_host(count):
    """Confine every thread outside a pinned native team to the first `count` CPUs."""
    team = {cpu_id(c) for c in NATIVE_CPUS}
    for tid, cpus in affinity_snapshot().items():
        if len(cpus) == 1 and cpus[0] in team:
            continue
        try:
            os.sched_setaffinity(int(tid), {cpu_id(c) for c in range(count)})
        except ProcessLookupError:
            pass
    torch.set_num_threads(count)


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

    @contextmanager
    def synced_stage(self, name, layer):
        """A stage bounded by synchronizations, so its span is its own host and GPU time."""
        torch.cuda.synchronize()
        start = self.host_ms()
        try:
            yield
            torch.cuda.synchronize()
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


COPIERS = {}


def copier(threads):
    """One unpinned native team per size. Its threads follow the host affinity of each case."""
    if threads is None:
        return None
    if threads not in COPIERS:
        from kvoffload.kimi_native import NativeCpuKernel
        COPIERS[threads] = NativeCpuKernel(threads)
    return COPIERS[threads]


def configure(adapter, case):
    set_copier(copier(case.copy_threads))
    adapter.split_batch_spans = case.batch_spans
    adapter.decode_backend = case.backend
    adapter.split_cpu_share = case.share
    adapter.split_schedule = case.schedule
    adapter.split_async_merge = case.async_merge
    adapter.split_cpu_kernel = case.cpu_kernel
    adapter.split_native_cpus = team_cpus(case) if case.cpu_threads else None
    adapter.split_native_chunk = case.cpu_chunk
    adapter.split_execution = 'concurrent' if case.share or case.schedule != 'fixed' else 'serial'
    adapter.decode_key_tile = case.gpu_tile or GPU_TILE
    adapter.split_cpu_key_tile = case.cpu_tile


def trajectory(model, adapter, restore, ids, n, case, steps, profile=None, synced=False):
    if case.host_cpus:
        pin_host(case.host_cpus)
    cache = restore()
    selector = adapter.selector
    if selector is not None:
        selector.fraction = case.fraction
    before = dict(selector.metrics) if selector is not None and case.fraction < 1 else None
    configure(adapter, case)
    adapter.split_observer = profile.stage if profile is not None else None
    # Synchronized stages cover the serial paths only. The concurrent split keeps host spans.
    serial = (profile.synced_stage if synced else profile.stage) if profile is not None else None
    adapter.decode_observer = serial
    if selector is not None:
        selector.observer = serial
    if serial is not None and case.schedule == 'fixed' and not case.share:
        adapter.split_observer = serial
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
        if case.schedule != 'fixed':
            balance = [{key: row[key] for key in BALANCE_FIELDS}
                       for row in map(resolve_balance, adapter.split_stats)]
        retrieval = {} if before is None else {key: selector.metrics[key] - before[key]
                                               for key in ('selected_tokens', 'kv_h2d_bytes')}
        return torch.cat(logits, dim=1).cpu(), dict(
            samples=timings, total_ms=sum(sample['ms'] for sample in timings), balance=balance,
            **retrieval)
    finally:
        for handle in handles:
            handle.remove()
        if selector is not None:
            selector.fraction = 1.
            selector.observer = None
        adapter.split_observer = adapter.decode_observer = None
        adapter.split_batch_spans = False
        set_copier(None)
        adapter.split_schedule = 'fixed'
        adapter.split_async_merge = False
        adapter.split_cpu_kernel = 'torch'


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
    outputs, digests = {}, {}
    cases = CASE_SETS[args.case_set]
    retrieval = next((case.name for case in cases if case.backend == 'selected'), None)
    try:
        for repeat in range(-1, args.repeats):
            order = list(cases)
            rng.shuffle(order)
            emit('round_started', context_tokens=n, repeat=repeat, order=[c.name for c in order])
            for case in order:
                logits, measured = trajectory(model, adapter, restore, ids, n, case, args.steps)
                if not torch.isfinite(logits).all():
                    raise ValueError(f'Non-finite logits for {case.name}')
                outputs.setdefault(case.name, logits)
                digest = tensor_hash(logits)
                emit('measurement', context_tokens=n, repeat=repeat, case=case.name,
                     logits_sha256=digest, **measured)
                # Two-ended partitions depend on timing. Every other path must repeat exactly.
                if case.schedule == 'fixed' and digest != digests.setdefault(case.name, digest):
                    raise ValueError(f'{case.name} changed its logits in round {repeat}')
        for case in cases:
            result = compare(outputs[CONTROL], outputs[case.name])
            agree = (outputs[CONTROL].argmax(-1) == outputs[case.name].argmax(-1)).sum().item()
            emit('numerical_comparison', context_tokens=n, reference=CONTROL, candidate=case.name,
                 argmax_matches=agree, steps=args.steps, **result)
            # A narrower host or another tiling is recorded, but only the control path must be exact.
            if case.backend == 'absorbed' and case.host_cpus in (None, args.threads) \
                    and case.gpu_tile is None and not result['bit_equal']:
                raise ValueError(f'{case.name} changed GPU-only logits')
            if case.matches is not None:
                paired = compare(outputs[case.matches], outputs[case.name])
                emit('paired_comparison', context_tokens=n, reference=case.matches,
                     candidate=case.name, **paired)
                if not paired['bit_equal']:
                    raise ValueError(f'{case.name} changed the logits of {case.matches}')
            if retrieval is not None and case.fraction < 1:
                agree = (outputs[retrieval].argmax(-1) == outputs[case.name].argmax(-1)).sum().item()
                emit('retrieval_comparison', context_tokens=n, reference=retrieval, candidate=case.name,
                     argmax_matches=agree, steps=args.steps, **compare(outputs[retrieval], outputs[case.name]))
        for profile_round in range(args.profile_rounds):
            order = list(cases)
            rng.shuffle(order)
            for case in order:
                profile = Profile()
                # Odd rounds synchronize around each serial stage; even rounds leave the queue alone.
                synced = args.case_set in ('fine10_stages', 'fine10_optimized') and profile_round % 2 == 1
                _, measured = trajectory(model, adapter, restore, ids, n, case, args.steps, profile,
                                         synced)
                emit('stage_profile', context_tokens=n, round=profile_round, case=case.name, synced=synced,
                     total_ms=measured['total_ms'], layers=profile.layers, stages=profile.stages)
        emit('prefix_complete', context_tokens=n)
    finally:
        adapter.close()
        while COPIERS:
            COPIERS.popitem()[1].close()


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
    parser.add_argument('--case-set', choices=tuple(CASE_SETS), default='overhead')
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1 or args.profile_rounds < 1 or args.threads != 6:
        parser.error('Expected positive counts and the six-thread team')
    if os.environ.get('OMP_WAIT_POLICY') != 'PASSIVE':
        parser.error('Set OMP_WAIT_POLICY=PASSIVE')
    for tid in affinity_snapshot():
        os.sched_setaffinity(int(tid), {cpu_id(c) for c in range(args.threads)})
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.output.open('x') as log:
        def emit(event, **fields):
            log.write(json.dumps(dict(event=event, time=time.time(), **fields), allow_nan=False) + '\n')
            log.flush()

        emit('started', case_set=args.case_set, cases=[asdict(case) for case in CASE_SETS[args.case_set]],
             steps=args.steps, repeats=args.repeats,
             profile_rounds=args.profile_rounds, threads=args.threads, seed=args.seed,
             torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
             **({'cpu_map': list(CPU_MAP)} if CPU_MAP else {}))
        try:
            model = load_model(args.model_dir, emit)
            measure(model, args.prefix, args, emit)
            emit('complete')
        except Exception as error:
            emit('failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
