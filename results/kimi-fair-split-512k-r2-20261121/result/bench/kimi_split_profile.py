"""Isolated Kimi MLA component/split profiling; no checkpoint or 1M runs.

CPU-only mode deliberately cannot calibrate CPU/GPU splits. CUDA mode must be
submitted using the course gpu-submit wrapper. Raw wall samples include explicit
completion synchronization; payload bytes describe application buffers, not PCIe
hardware counters. All attention runs use BF16 compressed KV and FP32 arithmetic.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REVISION = 'e1df551a447157d4658b573f9a695d57658590e9'


def selected_positions(length, block_size, fraction, seed):
    """Deterministic random blocks, sorted, with an exact partial final budget."""
    if length < 1 or block_size < 1 or not 0 < fraction <= 1:
        raise ValueError('Invalid selection geometry')
    count = max(1, math.ceil(length * fraction))
    generator = torch.Generator().manual_seed(seed)
    blocks = torch.randperm(math.ceil(length / block_size), generator=generator).tolist()
    positions = []
    for block in blocks:
        positions.extend(range(block * block_size, min(length, (block + 1) * block_size)))
        if len(positions) >= count:
            break
    return torch.tensor(sorted(positions[:count]), dtype=torch.int64)


def samples(operation, repeats, warmup, synchronize=None):
    for _ in range(warmup):
        operation()
        if synchronize:
            synchronize()
    if synchronize:
        synchronize()
    timings = []
    for _ in range(repeats):
        if synchronize:
            synchronize()
        start = time.perf_counter_ns()
        operation()
        if synchronize:
            synchronize()
        timings.append((time.perf_counter_ns() - start) / 1e6)
    return timings


def source_hashes():
    root = Path(__file__).resolve().parent.parent
    paths = ['bench/kimi_split_profile.py', 'analysis/kimi_split_cost.py',
             'kvoffload/kimi_cpu_attention.py', 'kvoffload/kimi_split.py']
    return {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
            for p in paths if (root / p).exists()}


def environment(device):
    record = dict(host=socket.gethostname(), platform=platform.platform(),
                  machine=platform.machine(), cpu=platform.processor(),
                  cpu_count=os.cpu_count(), torch=torch.__version__, python=sys.version,
                  cuda_runtime=torch.version.cuda, device=device,
                  thread_environment={k: os.environ.get(k) for k in
                                      ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')})
    if hasattr(os, 'sched_getaffinity'):
        record['affinity'] = sorted(os.sched_getaffinity(0))
    if device == 'cuda':
        props = torch.cuda.get_device_properties(0)
        record.update(gpu_name=props.name, gpu_total_bytes=props.total_memory,
                      gpu_capability=list(torch.cuda.get_device_capability()))
    return record


def record_measurement(emit, operation, label, args, fields, synchronize=None, **extra):
    values = samples(operation, args.repeats, args.warmup, synchronize)
    emit(dict(event='measurement', operation=label, **fields, **extra,
              samples_ms=values, median_ms=statistics.median(values),
              min_ms=min(values), max_ms=max(values)))


def cpu_components(emit, args, latent, shared, positions, fields):
    count = len(positions)
    payload = count * (args.rank + args.shared_dim) * 2
    c, r = latent.index_select(0, positions), shared.index_select(0, positions)
    target_c, target_r = torch.empty_like(c), torch.empty_like(r)
    def gather():
        torch.index_select(latent, 0, positions, out=target_c)
        torch.index_select(shared, 0, positions, out=target_r)
    # Block loops intentionally include Python dispatch; this is a baseline, not
    # claimed raw DRAM bandwidth. Every selected element is actually read/copied.
    runs = []
    start = 0
    for i in range(1, count + 1):
        if i == count or int(positions[i]) != int(positions[i - 1]) + 1:
            runs.append((start, i, int(positions[start])))
            start = i
    def block_pack():
        for a, b, source in runs:
            target_c[a:b].copy_(latent[source:source + b-a])
            target_r[a:b].copy_(shared[source:source + b-a])
    operations = {
        'cpu_contiguous_copy': lambda: (target_c.copy_(latent[:count]), target_r.copy_(shared[:count])),
        'cpu_contiguous_read_reduce_fp32': lambda: (latent[:count].sum(dtype=torch.float32), shared[:count].sum(dtype=torch.float32)),
        'cpu_gather_pack': gather,
        'cpu_block_pack': block_pack,
        'cpu_bf16_to_fp32': lambda: (c.float(), r.float()),
    }
    for label, operation in operations.items():
        record_measurement(emit, operation, label, args, fields, application_kv_bytes=payload,
                           timing_scope='operation incl. Python dispatch; allocation included for conversion')
    return c, r


def cuda_components(emit, args, c, r, fields):
    host_c, host_r = c.pin_memory(), r.pin_memory()
    dev_c, dev_r = c.to('cuda'), r.to('cuda')
    sync = torch.cuda.synchronize
    def h2d():
        dev_c.copy_(host_c, non_blocking=True)
        dev_r.copy_(host_r, non_blocking=True)
    def d2h():
        host_c.copy_(dev_c, non_blocking=True)
        host_r.copy_(dev_r, non_blocking=True)
    payload = (c.numel() + r.numel()) * c.element_size()
    for label, operation in [('h2d_pinned', h2d), ('d2h_pinned', d2h),
                             ('cuda_sync', lambda: None),
                             ('cuda_launch_add', lambda: dev_c[:1].add_(0))]:
        record_measurement(emit, operation, label, args, fields, sync,
                           application_kv_bytes=payload if label in ('h2d_pinned', 'd2h_pinned') else 0,
                           timing_scope='preallocated buffers; host wall through CUDA completion')


def attention_profiles(emit, args, latent, shared, positions, c, r, fields):
    from kvoffload.kimi_cpu_attention import absorbed_partial, merge_partials
    count, length = len(positions), len(latent)
    ql = torch.randn(args.heads, 1, args.rank)
    qs = torch.randn(args.heads, 1, args.shared_dim)
    qp = torch.tensor([length - 1], dtype=torch.int64)
    scale = 1 / math.sqrt(args.nope_dim + args.shared_dim)
    def partial(q1, q2, x, y, kp, queryp):
        return absorbed_partial(q1, q2, x, y, kp, queryp, scale, key_tile=args.key_tile)
    record_measurement(emit, lambda: partial(ql, qs, c, r, positions, qp),
                       'cpu_attention', args, fields,
                       timing_scope='prepacked CPU BF16 KV, FP32 Q; includes validation, KV conversion and reduction')
    if args.device != 'cuda':
        return
    qlg, qsg, qpg = ql.cuda(), qs.cuda(), qp.cuda()
    cg, rg, pg = c.cuda(), r.cuda(), positions.cuda()
    reference, reference_lse = partial(qlg, qsg, cg, rg, pg, qpg)
    record_measurement(emit, lambda: partial(qlg, qsg, cg, rg, pg, qpg),
                       'gpu_attention', args, fields, torch.cuda.synchronize,
                       timing_scope='device-resident BF16 KV, FP32 Q; includes position validation CUDA synchronizations, KV conversion and reduction')
    del cg, rg, pg
    # One worker owns CPU computation. Main thread owns CUDA. The concurrent
    # experiment deliberately includes contention between CPU attention and CPU
    # gather/pin staging for the GPU branch; overlap is measured, not assumed.
    def initialize_worker():
        torch.set_num_threads(fields['threads'])
    with ThreadPoolExecutor(max_workers=1, initializer=initialize_worker) as executor:
        worker_threads = executor.submit(torch.get_num_threads).result()
        if worker_threads != fields['threads']:
            raise RuntimeError('CPU worker thread count differs from profile configuration')
        for share in args.cpu_shares:
            cut = int(math.floor(count * share))
            cpu_pos, gpu_pos = positions[:cut], positions[cut:]
            cpu_c = torch.empty(cut, args.rank, dtype=torch.bfloat16)
            cpu_r = torch.empty(cut, args.shared_dim, dtype=torch.bfloat16)
            pin_c = torch.empty(count-cut, args.rank, dtype=torch.bfloat16, pin_memory=True)
            pin_r = torch.empty(count-cut, args.shared_dim, dtype=torch.bfloat16, pin_memory=True)
            pin_p = gpu_pos.pin_memory()
            gpu_c, gpu_r, gpu_p = pin_c.cuda(), pin_r.cuda(), pin_p.cuda()
            host_ql, host_qs = torch.empty_like(ql, pin_memory=True), torch.empty_like(qs, pin_memory=True)
            host_out = torch.empty_like(reference, device='cpu', pin_memory=True)
            host_lse = torch.empty_like(reference_lse, device='cpu', pin_memory=True)
            dev_out, dev_lse = torch.empty_like(reference), torch.empty_like(reference_lse)
            def cpu_branch():
                torch.index_select(latent, 0, cpu_pos, out=cpu_c)
                torch.index_select(shared, 0, cpu_pos, out=cpu_r)
                return partial(host_ql, host_qs, cpu_c, cpu_r, cpu_pos, qp)
            def gpu_branch():
                torch.index_select(latent, 0, gpu_pos, out=pin_c)
                torch.index_select(shared, 0, gpu_pos, out=pin_r)
                gpu_c.copy_(pin_c, non_blocking=True)
                gpu_r.copy_(pin_r, non_blocking=True)
                gpu_p.copy_(pin_p, non_blocking=True)
                return partial(qlg, qsg, gpu_c, gpu_r, gpu_p, qpg)
            def run(mode):
                if cut:
                    host_ql.copy_(qlg, non_blocking=True)
                    host_qs.copy_(qsg, non_blocking=True)
                    torch.cuda.synchronize()  # CPU cannot consume unfinished Q.
                future = executor.submit(cpu_branch) if cut and mode == 'concurrent' else None
                cpu_result = cpu_branch() if cut and mode == 'serial' else None
                gpu_result = gpu_branch() if count-cut else None
                if future is not None:
                    cpu_result = future.result()
                if cpu_result is not None:
                    host_out.copy_(cpu_result[0])
                    host_lse.copy_(cpu_result[1])
                    dev_out.copy_(host_out, non_blocking=True)
                    dev_lse.copy_(host_lse, non_blocking=True)
                    cpu_result = (dev_out, dev_lse)
                if gpu_result is None:
                    return cpu_result
                if cpu_result is None:
                    return gpu_result
                return merge_partials(*cpu_result, *gpu_result)
            for mode in ('serial', 'concurrent'):
                actual, actual_lse = run(mode)
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, reference, atol=3e-5, rtol=5e-4)
                torch.testing.assert_close(actual_lse, reference_lse, atol=3e-5, rtol=5e-5)
                record_measurement(emit, lambda: run(mode), 'split_' + mode, args, fields,
                                   torch.cuda.synchronize, cpu_share=share,
                                   actual_cpu_share=cut/count, cpu_tokens=cut, gpu_tokens=count-cut,
                                   worker_intraop_threads=worker_threads,
                                   concurrent_cpu_contention='main-thread gather and CPU worker each use configured intra-op limit',
                                   application_kv_h2d_bytes=(count-cut)*(args.rank+args.shared_dim)*2,
                                   application_position_h2d_bytes=(count-cut)*8,
                                   query_d2h_bytes=(ql.numel()+qs.numel())*4 if cut else 0,
                                   partial_h2d_bytes=(reference.numel()+reference_lse.numel())*4 if cut else 0,
                                   correctness='passed same-input full GPU partial comparison',
                                   timing_scope='Q D2H + both gathers + pinned KV/position H2D + CPU/GPU attention incl. position-validation CUDA synchronizations + partial H2D + merge + completion; excludes selection, query absorption, final projection, buffer allocation',
                                   implementation_scope='prepacked subset baseline; not contiguous-run adapter execution')


@torch.inference_mode()
def adapter_profiles(emit, args, latent, shared, positions, fields):
    """Measure the implemented in-place CPU adapter, including projections."""
    from kvoffload.kimi_split import split_decode
    weight = (torch.randn(args.heads * (args.nope_dim + args.value_dim), args.rank)
              / math.sqrt(args.rank)).bfloat16().cuda()
    module = SimpleNamespace(num_heads=args.heads, kv_lora_rank=args.rank,
                             qk_nope_head_dim=args.nope_dim, qk_rope_head_dim=args.shared_dim,
                             v_head_dim=args.value_dim, scaling=1 / math.sqrt(args.nope_dim + args.shared_dim),
                             layer_idx=0, kv_b_proj=SimpleNamespace(weight=weight))
    query = torch.randn(1, args.heads, 1, args.nope_dim + args.shared_dim).bfloat16().cuda()
    storage = SimpleNamespace(latent=latent, shared=shared, length=len(latent))
    reference = split_decode(module, query, storage, key_tile=args.key_tile,
                             cpu_share=0., selected_positions=positions)
    for share in args.cpu_shares:
        def operation():
            return split_decode(module, query, storage, key_tile=args.key_tile,
                                cpu_share=share, selected_positions=positions)
        actual = operation()
        torch.cuda.synchronize()
        # BF16 output rounding can straddle one representable value after
        # changing reduction order. The component kernel has separate FP32
        # correctness gates; record the actual adapter error as well.
        torch.testing.assert_close(actual, reference, atol=2e-3, rtol=1e-2)
        delta = actual.float() - reference.float()
        relative_l2 = float(delta.norm() / reference.float().norm().clamp_min(1e-12))
        maximum_error = float(delta.abs().max())
        cut = math.floor(len(positions) * share)
        record_measurement(emit, operation, 'dispatch_serial', args, fields,
                           torch.cuda.synchronize, cpu_share=share,
                           actual_cpu_share=cut / len(positions), cpu_tokens=cut,
                           gpu_tokens=len(positions)-cut,
                           application_kv_h2d_bytes=(len(positions)-cut)*(args.rank+args.shared_dim)*2,
                           query_d2h_bytes=args.heads*(args.rank+args.shared_dim)*4 if cut else 0,
                           partial_h2d_bytes=args.heads*(args.rank+1)*4 if cut else 0,
                           correctness='passed BF16 output comparison to same-input share0 adapter',
                           correctness_atol=2e-3, correctness_rtol=1e-2,
                           output_relative_l2=relative_l2, output_max_absolute_error=maximum_error,
                           implementation_scope='actual contiguous-run split_decode adapter',
                           timing_scope='fixed selected set; includes partitioning, GPU query absorption, CPU in-place views of pinned cache, bounded pinned KV H2D, query D2H, position creation/validation, partial H2D/merge, GPU value projection and completion; excludes selector/model/current KV append')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--contexts', type=int, nargs='+', default=[4096, 16384])
    p.add_argument('--validation-contexts', type=int, nargs='*', default=[8192])
    p.add_argument('--fractions', type=float, nargs='+', default=[.1, 1.])
    p.add_argument('--block-sizes', type=int, nargs='+', default=[16, 256])
    p.add_argument('--threads', type=int, nargs='+', default=[1, 4])
    p.add_argument('--cpu-shares', type=float, nargs='+', default=[0., .5, 1.])
    p.add_argument('--repeats', type=int, default=7)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--seed', type=int, default=750)
    p.add_argument('--heads', type=int, default=32)
    p.add_argument('--rank', type=int, default=512)
    p.add_argument('--shared-dim', type=int, default=64)
    p.add_argument('--nope-dim', type=int, default=128)
    p.add_argument('--value-dim', type=int, default=128)
    p.add_argument('--key-tile', type=int, default=4096)
    p.add_argument('--max-seconds', type=int, default=900)
    p.add_argument('--skip-attention', action='store_true')
    return p


def validate_args(args):
    if set(args.contexts) & set(args.validation_contexts):
        raise ValueError('Fit and held-out contexts must be disjoint')
    if not args.contexts or any(n < 1 or n > 131072 for n in args.contexts + args.validation_contexts):
        raise ValueError('Contexts must be positive and <=131072; 1M is prohibited')
    if any(x < 1 for x in args.threads + args.block_sizes + [args.heads, args.rank, args.shared_dim, args.nope_dim, args.value_dim, args.key_tile, args.repeats, args.max_seconds]):
        raise ValueError('Dimensions, threads, blocks, repetitions, and time cap must be positive')
    if args.warmup < 0 or any(not 0 < f <= 1 for f in args.fractions):
        raise ValueError('Invalid warmup/fraction')
    if not args.cpu_shares or 0. not in args.cpu_shares or any(not 0 <= s <= 1 for s in args.cpu_shares):
        raise ValueError('CPU shares must lie in [0,1] and include 0')
    max_bytes = max(args.contexts + args.validation_contexts) * (args.rank + args.shared_dim) * 2
    if max_bytes > 512 * 1024**2:
        raise ValueError('Compressed history exceeds 512 MiB profile cap')
    if len(args.threads)*len(args.block_sizes)*len(args.fractions)*(len(args.contexts)+len(args.validation_contexts)) > 256:
        raise ValueError('Sweep exceeds 256 cases')


def main(argv=None):
    args = parser().parse_args(argv)
    validate_args(args)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; refusing CPU fallback')
    torch.set_num_interop_threads(1)
    # Reduced mantissa/TF32 would confound CPU-versus-GPU FP32 correctness.
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x') as handle:
        def emit(row):
            handle.write(json.dumps(row, sort_keys=True) + '\n')
            handle.flush()
        emit(dict(event='started', schema='kimi-split-profile-v1', args=vars(args),
                  environment=environment(args.device), source_sha256=source_hashes(),
                  model_revision=REVISION, checkpoint_loaded=False,
                  input='seeded synthetic BF16 compressed latents and FP32 absorbed Q',
                  caveats=['component timing does not predict answers or EOS',
                           'CPU-only host measurements cannot calibrate a different server',
                           'reused buffers/hot-cache microbenchmark; no DRAM bandwidth claim']))
        started = time.monotonic()
        try:
            for threads in args.threads:
                torch.set_num_threads(threads)
                for length in args.contexts + args.validation_contexts:
                    torch.manual_seed(args.seed + length)
                    latent = torch.randn(length, args.rank).bfloat16()
                    shared = torch.randn(length, args.shared_dim).bfloat16()
                    if args.device == 'cuda':
                        # Match KimiCapacityOffload's actual GPU-model CPU cache.
                        # Pinning is cache allocation, outside per-token timings.
                        latent, shared = latent.pin_memory(), shared.pin_memory()
                    for block in args.block_sizes:
                        for fraction in args.fractions:
                            if time.monotonic()-started >= args.max_seconds:
                                raise TimeoutError('Reached profile wall budget between bounded cases')
                            positions = selected_positions(length, block, fraction, args.seed)
                            fields = dict(threads=threads, context_tokens=length, selected_tokens=len(positions),
                                          block_size=block, retrieval_fraction=fraction,
                                          dataset='holdout' if length in args.validation_contexts else 'fit',
                                          heads=args.heads, rank=args.rank, shared_dim=args.shared_dim,
                                          nope_dim=args.nope_dim, value_dim=args.value_dim,
                                          host_cache_pinned=latent.is_pinned() and shared.is_pinned(),
                                          key_tile=args.key_tile, storage_dtype='bfloat16', compute_dtype='float32',
                                          layout='token-major contiguous compressed latent/shared',
                                          selection_sha256=hashlib.sha256(positions.numpy().tobytes()).hexdigest())
                            c, r = cpu_components(emit, args, latent, shared, positions, fields)
                            if args.device == 'cuda':
                                cuda_components(emit, args, c, r, fields)
                            if not args.skip_attention:
                                attention_profiles(emit, args, latent, shared, positions, c, r, fields)
                                if args.device == 'cuda':
                                    adapter_profiles(emit, args, latent, shared, positions, fields)
            emit(dict(event='experiment_complete', elapsed_seconds=time.monotonic()-started))
        except Exception as error:
            emit(dict(event='failed', error_type=type(error).__name__, error=str(error),
                      elapsed_seconds=time.monotonic()-started))
            raise


if __name__ == '__main__':
    main()
