"""Opt-in CPU/GPU MLA split over the existing selected token union.

Compressed BF16 history remains on CPU. The CPU branch reads contiguous cache
views and computes in FP32; only the GPU branch transfers its history tiles.
Both branches return normalized latent values and natural-log normalizers.
Projection weights remain on the model device and the merged latent output is
projected once. A persistent optional CPU worker overlaps the two partitions;
the default remains the original serial dispatch.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
import os
import threading
import time

import torch

from kvoffload.kimi_cpu_attention import (
    merge_partials, partition_positions,
    prepare_absorbed_query, project_latent_output,
)
from kvoffload.kimi_latent import absorbed_decode, iter_gpu_batches, iter_gpu_claims
from kvoffload.kimi_selective import SharedBlockSelector
from kvoffload.kimi_two_ended import PacedGpuClaims, TwoEndedClaims


DEFAULT_CPU_KEY_TILE = 4096
# The GPU can wait for at most one in-flight CPU tile when the two ends meet.
TWO_ENDED_CPU_KEY_TILE = 1024
TWO_ENDED_SCHEDULES = ('two_ended', 'two_ended_paced')
SCHEDULES = ('fixed', *TWO_ENDED_SCHEDULES)


class _PinnedPartial:
    """Reusable pinned buffers that move a CPU partial to the GPU without a stream sync.

    ``non_blocking`` only takes effect from pinned memory. Each reuse first waits
    for the copy queued by the previous layer, so a buffer is never overwritten
    or freed while the GPU may still read it.
    """
    def __init__(self):
        self.output = self.lse = self.copied = None

    def to_device(self, output, lse, device):
        if self.copied is None:
            self.copied = torch.cuda.Event()
        else:
            self.copied.synchronize()
        if self.output is None or self.output.shape != output.shape:
            self.output = torch.empty(output.shape, dtype=output.dtype, pin_memory=True)
            self.lse = torch.empty(lse.shape, dtype=lse.dtype, pin_memory=True)
        self.output.copy_(output)
        self.lse.copy_(lse)
        moved = self.output.to(device, non_blocking=True), self.lse.to(device, non_blocking=True)
        # The copy runs on the target device, which may not be the current CUDA device.
        self.copied.record(torch.cuda.current_stream(device))
        return moved


def _timing_event(device):
    event = torch.cuda.Event(enable_timing=True)
    event.record(torch.cuda.current_stream(device))
    return event


def _partial_to_device(cpu_worker, output, lse, device, async_merge):
    if async_merge and device.type == 'cuda':
        return cpu_worker.partial.to_device(output, lse, device)
    return output.to(device), lse.to(device)


class SplitCPUWorker:
    """One bounded, persistent CPU team, shared by successive MLA layers.

    Only CPU tensors enter this thread. The caller completes query D2H before
    submitting, and joins before consuming the partial or mutating the cache.
    Affinity is an explicit experiment setting, not a production default.
    """
    def __init__(self, cpus=None, threads=None, native=False, chunk=None):
        if native and threads is None:
            raise ValueError('The native CPU kernel needs an explicit thread count')
        self.partial = _PinnedPartial()
        self.host_tail = 0.
        self.native = native
        self.kernel = None
        cpu_list = None if cpus is None else tuple(cpus)
        if native:
            from kvoffload.kimi_native import DEFAULT_CHUNK, NativeCpuKernel
            self.kernel = NativeCpuKernel(threads, cpu_list, chunk=chunk or DEFAULT_CHUNK)

        def initialize():
            if cpu_list is not None:
                # The native pool pins its helpers; this thread is its first worker.
                os.sched_setaffinity(0, {cpu_list[0]} if native else set(cpu_list))
            if threads is not None:
                count = 1 if native else threads
                # A thread's first PyTorch use adopts the latest process-wide count, which a
                # later worker may have changed. Use it now so this thread keeps its own.
                torch.set_num_threads(count)
                torch.get_num_threads()
                torch.set_num_threads(count)
        self.pool = ThreadPoolExecutor(max_workers=1, initializer=initialize,
                                       thread_name_prefix='kimi-mla-cpu')
        self.thread_id = self.pool.submit(threading.get_native_id).result()

    def softmax(self, q_latent, q_shared, scale):
        if self.kernel is not None:
            return self.kernel.softmax(q_latent, q_shared, scale)
        return _OnlineSoftmax(q_latent, q_shared, scale)

    def submit(self, operation):
        @torch.inference_mode()
        def run():
            return operation()
        return self.pool.submit(run)

    def observe_host_tail(self, seconds):
        self.host_tail = seconds if not self.host_tail else (self.host_tail + seconds)/2

    def close(self):
        self.pool.shutdown(wait=True)
        if self.kernel is not None:
            self.kernel.close()


def _block_runs(history_length, block_ids, block_size):
    """Merge selected block IDs into sorted, disjoint (begin, end) ranges."""
    ids = block_ids.tolist() if isinstance(block_ids, torch.Tensor) else list(block_ids)
    if not ids:
        return []
    block_count = (history_length + block_size - 1) // block_size
    unique_ids = sorted(set(ids))
    if unique_ids[0] < 0 or unique_ids[-1] >= block_count:
        raise ValueError("Selected block lies outside the history")
    runs = []
    for block in unique_ids:
        begin = block * block_size
        end = min(history_length, begin + block_size)
        if runs and runs[-1][1] == begin:
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((begin, end))
    return runs


def _split_runs(runs, cpu_tokens):
    """Assign the first ``cpu_tokens`` positions across sorted runs to CPU."""
    cpu_runs, gpu_runs = [], []
    remaining = cpu_tokens
    for begin, end in runs:
        length = end - begin
        if remaining <= 0:
            gpu_runs.append((begin, end))
        elif remaining >= length:
            cpu_runs.append((begin, end))
            remaining -= length
        else:
            mid = begin + remaining
            cpu_runs.append((begin, mid))
            gpu_runs.append((mid, end))
            remaining = 0
    return cpu_runs, gpu_runs


def _runs(positions):
    """Yield contiguous absolute ranges without copying compressed KV."""
    if isinstance(positions, range):
        if positions:
            yield positions.start, positions.stop
        return
    if isinstance(positions, (list, tuple)):
        for begin, end in positions:
            if begin < end:
                yield begin, end
        return
    if not positions.numel():
        return
    values = positions.tolist()
    start = previous = values[0]
    for position in values[1:]:
        if position != previous + 1:
            yield start, previous + 1
            start = position
        previous = position
    yield start, previous + 1


def _tile_spans(runs, tile):
    for begin, end in runs:
        for start in range(begin, end, tile):
            yield start, min(end, start + tile)


def _batch_spans(runs, tile):
    """Pack contiguous runs into tile-bounded batches for GPU execution."""
    batches = []
    current = []
    size = 0
    for begin, end in runs:
        pos = begin
        while pos < end:
            take = min(end - pos, tile - size)
            current.append((pos, pos + take))
            pos += take
            size += take
            if size == tile:
                batches.append(current)
                current = []
                size = 0
    if current:
        batches.append(current)
    return batches


def _gpu_storage(storage, query):
    # The optional prefetch hook supplies GPU-cached tiles at this boundary.
    return nullcontext(storage)


class _OnlineSoftmax:
    """FP32 online-softmax state for one decode query over successive tiles."""
    def __init__(self, q_latent, q_shared, scale):
        device = q_latent.device
        heads, _, rank = q_latent.shape
        self.ql = q_latent[:, 0].float()
        self.qs = q_shared[:, 0].float()
        self.scale = scale
        self.running_max = torch.full((heads, 1), -torch.inf, dtype=torch.float32, device=device)
        self.denominator = torch.zeros_like(self.running_max)
        self.numerator = torch.zeros((heads, rank), dtype=torch.float32, device=device)

    def update(self, latent_tile, shared_tile):
        c = latent_tile.float()
        s = shared_tile.float()
        scores = (self.ql @ c.T + self.qs @ s.T) * self.scale
        next_max = torch.maximum(self.running_max, scores.amax(-1, keepdim=True))
        safe_max = next_max.masked_fill(~torch.isfinite(next_max), 0)
        correction = (self.running_max - safe_max).exp()
        probability = (scores - safe_max).exp()
        self.numerator = self.numerator * correction + probability @ c
        self.denominator = self.denominator * correction + probability.sum(-1, keepdim=True)
        self.running_max = next_max

    def finish(self):
        valid = self.denominator > 0
        output = self.numerator / torch.where(valid, self.denominator, 1)
        lse = torch.where(valid, self.running_max + self.denominator.log(), -torch.inf)
        return output.unsqueeze(1), lse


def _partition_partial(q_latent, q_shared, storage, positions, query_positions,
                       scale, key_tile, softmax=None):
    """FP32 online-softmax partial attention over sorted valid decode positions.

    During single-token decode every position in ``storage`` is strictly
    causally visible (``pos <= storage.length - 1``), so this avoids per-tile
    ``torch.arange`` allocations, blocking CUDA position checks, redundant
    causal masking, and per-tile LSE merges.
    """
    device = q_latent.device
    heads, _, rank = q_latent.shape
    runs = list(_runs(positions))
    if not runs:
        return (
            torch.zeros((heads, 1, rank), dtype=torch.float32, device=device),
            torch.full((heads, 1), -torch.inf, dtype=torch.float32, device=device),
        )
    state = (softmax or _OnlineSoftmax)(q_latent, q_shared, scale)
    if device.type == 'cuda':
        tile_iter = iter_gpu_batches(storage, _batch_spans(runs, key_tile), device)
    else:
        tile_iter = ((storage.latent[start:stop], storage.shared[start:stop])
                     for start, stop in _tile_spans(runs, key_tile))
    for latent_tile, shared_tile in tile_iter:
        state.update(latent_tile, shared_tile)
    return state.finish()


def _two_ended_attention(module, query, storage, runs, key_tile, cpu_key_tile,
                         cpu_worker, stage, paced=False, async_merge=False, batch_spans=False):
    """Let the CPU and GPU consume the history from opposite ends until they meet."""
    with stage('query_absorption'):
        q_latent, q_shared = prepare_absorbed_query(module, query)
    with stage('query_d2h'):
        cpu_query = (q_latent.cpu(), q_shared.cpu())
    claims = TwoEndedClaims(runs)
    total = claims.back
    started = time.perf_counter()

    def cpu():
        with stage('cpu_partition'):
            state = cpu_worker.softmax(*cpu_query, module.scaling)
            tokens = 0
            # One call per claim gives the whole team every window. One call per span leaves
            # most of the team idle when retrieval has cut the history into short runs.
            batched = batch_spans and hasattr(state, 'update_spans')
            while (spans := claims.claim_front(cpu_key_tile)) is not None:
                if batched:
                    state.update_spans(storage.latent, storage.shared, spans)
                    tokens += sum(end - begin for begin, end in spans)
                    continue
                for begin, end in spans:
                    state.update(storage.latent[begin:end], storage.shared[begin:end])
                    tokens += end - begin
            output, lse = state.finish()
        return output, lse, tokens, time.perf_counter() - started

    gpu_tokens = 0
    on_cuda = query.device.type == 'cuda'
    # On CUDA the tile after the last synchronized one is still running at each claim.
    pacer = PacedGpuClaims(claims, key_tile, cpu_key_tile, int(on_cuda),
                           cpu_worker.host_tail if async_merge else 0.) if paced else None

    def claim_gpu():
        nonlocal gpu_tokens
        spans = pacer.claim(time.perf_counter()) if paced else claims.claim_back(key_tile)
        if spans is not None:
            gpu_tokens += sum(end - begin for begin, end in spans)
        return spans

    # GPU time comes from events so that timing never blocks the host on queued work.
    gpu_begin = _timing_event(query.device) if on_cuda else None
    future = cpu_worker.submit(cpu)
    try:
        with stage('gpu_partition'):
            state = _OnlineSoftmax(q_latent, q_shared, module.scaling)
            for latent_tile, shared_tile in iter_gpu_claims(storage, claim_gpu,
                                                            min(key_tile, total), query.device):
                state.update(latent_tile, shared_tile)
            gpu_out, gpu_lse = state.finish()
            gpu_end = _timing_event(query.device) if on_cuda else None
        gpu_seconds = None if on_cuda else time.perf_counter() - started
        with stage('wait_cpu'):
            cpu_out, cpu_lse, cpu_tokens, cpu_seconds = future.result()
    except BaseException:
        claims.stop()
        future.exception()
        raise
    if cpu_tokens + gpu_tokens != total:
        raise RuntimeError('Two-ended schedule lost or repeated history tokens')
    tail_began = time.perf_counter()
    with stage('partial_h2d_merge'):
        cpu_out, cpu_lse = _partial_to_device(cpu_worker, cpu_out, cpu_lse, query.device, async_merge)
        output, _ = merge_partials(gpu_out, gpu_lse, cpu_out, cpu_lse)
    with stage('value_projection'):
        result = project_latent_output(module, output, query.dtype)
    if async_merge:
        cpu_worker.observe_host_tail(time.perf_counter() - tail_began)
    query_bytes = (q_latent.numel() + q_shared.numel()) * 4
    partial_bytes = (output.numel() + gpu_lse.numel()) * 4
    balance = dict(cpu_tokens=cpu_tokens, gpu_tokens=gpu_tokens,
                   balance_share=cpu_tokens / total, cpu_partition_ms=cpu_seconds * 1e3)
    if on_cuda:
        balance['gpu_timing'] = (gpu_begin, gpu_end)
    else:
        balance.update(gpu_partition_ms=gpu_seconds * 1e3,
                       balance_gap_ms=(cpu_seconds - gpu_seconds) * 1e3)
    return result, query_bytes, partial_bytes, balance


def resolve_balance(row):
    """Fill GPU timing once the queued work has finished, e.g. after a step sync."""
    timing = row.pop('gpu_timing', None)
    if timing is not None:
        row['gpu_partition_ms'] = timing[0].elapsed_time(timing[1])
        row['balance_gap_ms'] = row['cpu_partition_ms'] - row['gpu_partition_ms']
    return row


def _split_attention(module, query, storage, cpu_positions, gpu_positions,
                     cpu_tokens, key_tile, cpu_worker, stage, cpu_key_tile=None,
                     async_merge=False):
    effective_cpu_tile = key_tile if cpu_key_tile is None else cpu_key_tile
    with stage('query_absorption'):
        q_latent, q_shared = prepare_absorbed_query(module, query)
    cpu_inputs = None

    def cpu():
        with stage('cpu_partition'):
            native = {'softmax': cpu_worker.softmax} if cpu_worker and cpu_worker.native else {}
            return _partition_partial(*cpu_inputs, storage, cpu_positions,
                                      None, module.scaling, effective_cpu_tile, **native)

    future = None
    if cpu_worker is not None and cpu_tokens:
        with stage('query_d2h'):
            cpu_inputs = (q_latent.cpu(), q_shared.cpu())
        future = cpu_worker.submit(cpu)
    # Join even on GPU failure: the caller may then restore/release storage.
    try:
        with stage('gpu_partition'), _gpu_storage(storage, query) as gpu_storage:
            gpu_out, gpu_lse = _partition_partial(
                q_latent, q_shared, gpu_storage, gpu_positions, None,
                module.scaling, key_tile)
        if cpu_tokens:
            if future is None:
                with stage('query_d2h'):
                    cpu_inputs = (q_latent.cpu(), q_shared.cpu())
                cpu_out, cpu_lse = cpu()
            else:
                with stage('wait_cpu'):
                    cpu_out, cpu_lse = future.result()
            with stage('partial_h2d_merge'):
                cpu_out, cpu_lse = _partial_to_device(cpu_worker, cpu_out, cpu_lse,
                                                      query.device, async_merge)
                output, _ = merge_partials(gpu_out, gpu_lse, cpu_out, cpu_lse)
        else:
            output = gpu_out
    finally:
        if future is not None:
            future.result()
    with stage('value_projection'):
        result = project_latent_output(module, output, query.dtype)
    query_bytes = (q_latent.numel() + q_shared.numel()) * 4
    partial_bytes = (output.numel() + gpu_lse.numel()) * 4
    return result, query_bytes, partial_bytes


def split_decode(module, query, storage, key_tile=4096, cpu_share=0.,
                 selector=None, stats=None, selected_positions=None,
                 cpu_worker=None, observer=None, cpu_key_tile=None, schedule='fixed',
                 async_merge=False, batch_spans=False):
    """Decode one token over full history or a selector's shared block union.

With ``schedule='fixed'``, ``cpu_share`` is a load-time setting and a
deterministic prefix of the sorted selected positions is assigned to CPU.
With ``schedule='two_ended'``, ``cpu_share`` must be 0: the CPU claims tiles
from the front and the GPU from the back until they meet, so the split is
found at run time and can differ between runs. ``schedule='two_ended_paced'``
also sizes GPU claims from rates measured in the layer, so the CPU is not left
idle while the GPU finishes tiles it claimed early.
``async_merge`` moves the CPU partial through pinned buffers, so the host queues
the merge behind running GPU work instead of waiting for it. It needs a worker.
``key_tile`` controls GPU streaming/compute tiles, while ``cpu_key_tile``
independently bounds CPU tile working sets (defaulting to ``min(key_tile, 4096)``,
or ``min(key_tile, 1024)`` for two-ended scheduling, so large GPU tiles do not
thrash CPU caches).
``selected_positions`` optionally supplies a sorted unique CPU int64 target
set for component validation. A selector already includes its sink/recent
blocks; block ranges are merged and partitioned directly without expanding
per-token position tensors.
"""
    if query.ndim != 4 or query.shape[0] != 1 or query.shape[2] != 1:
        raise ValueError("Split decode requires batch one and one query")
    if storage.length < 1 or key_tile < 1:
        raise ValueError("Split decode requires nonempty history and positive key tile")
    if cpu_key_tile is not None and (isinstance(cpu_key_tile, bool) or cpu_key_tile < 1):
        raise ValueError("Split decode CPU key tile must be positive")
    if storage.latent.device.type != 'cpu' or storage.shared.device.type != 'cpu':
        raise ValueError("Split decode history must remain on CPU")
    if isinstance(cpu_share, bool) or not math.isfinite(cpu_share) or not 0 <= cpu_share <= 1:
        raise ValueError("CPU share must be finite and in [0,1]")
    if selector is not None and selected_positions is not None:
        raise ValueError("Use either selector or explicit selected positions")
    if schedule not in SCHEDULES:
        raise ValueError("Unknown split schedule")
    two_ended = schedule in TWO_ENDED_SCHEDULES
    if two_ended and (cpu_worker is None or cpu_share != 0):
        raise ValueError("Two-ended scheduling requires a CPU worker and CPU share 0")
    if async_merge and cpu_worker is None:
        raise ValueError("Asynchronous merge requires a CPU worker")

    default_cpu_tile = TWO_ENDED_CPU_KEY_TILE if two_ended else DEFAULT_CPU_KEY_TILE
    effective_cpu_tile = min(key_tile, default_cpu_tile) if cpu_key_tile is None else cpu_key_tile
    full_history = selected_positions is None and (
        selector is None or isinstance(selector, SharedBlockSelector) and selector.fraction == 1.)
    if full_history:
        selected_tokens = storage.length
        cpu_tokens = math.floor(selected_tokens * cpu_share)
        cpu_positions = range(cpu_tokens)
        gpu_positions = range(cpu_tokens, selected_tokens)
        trace_callback = getattr(selector, 'trace_callback', None)
        if trace_callback is not None:
            blocks = range(math.ceil(selected_tokens / selector.block_size))
            trace_callback(module, list(blocks), selected_tokens)
    elif selected_positions is None:
        blocks = selector.select_blocks(module, query, storage)
        runs = _block_runs(storage.length, blocks, selector.block_size)
        selected_tokens = sum(end - begin for begin, end in runs)
        if selected_tokens == 0:
            raise ValueError("Split decode target cannot be empty")
        cpu_tokens = math.floor(selected_tokens * cpu_share)
        cpu_positions, gpu_positions = _split_runs(runs, cpu_tokens)
    else:
        selected_tokens = selected_positions.numel()
        if selected_tokens == 0:
            raise ValueError("Split decode target cannot be empty")
        if int(selected_positions.max()) >= storage.length:
            raise ValueError("Selected position exceeds populated history")
        cpu_positions, gpu_positions = partition_positions(selected_positions, cpu_share)
        cpu_tokens = cpu_positions.numel()
    gpu_tokens = selected_tokens - cpu_tokens

    def stage(name):
        return observer(name, module.layer_idx) if observer else nullcontext()

    balance = None
    if two_ended:
        result, query_bytes, partial_bytes, balance = _two_ended_attention(
            module, query, storage, list(_runs(gpu_positions)), key_tile,
            effective_cpu_tile, cpu_worker, stage, paced=schedule == 'two_ended_paced',
            async_merge=async_merge, batch_spans=batch_spans)
        cpu_tokens, gpu_tokens = balance['cpu_tokens'], balance['gpu_tokens']
    elif selected_tokens == storage.length and not cpu_tokens:
        with stage('gpu_partition'), _gpu_storage(storage, query) as gpu_storage:
            result = absorbed_decode(module, query, gpu_storage, key_tile=key_tile)
        query_bytes = partial_bytes = 0
    else:
        result, query_bytes, partial_bytes = _split_attention(
            module, query, storage, cpu_positions, gpu_positions, cpu_tokens,
            key_tile, cpu_worker, stage, cpu_key_tile=effective_cpu_tile,
            async_merge=async_merge)
    payload = (storage.latent.shape[-1] + storage.shared.shape[-1]) * storage.latent.element_size()
    on_cuda = query.device.type == 'cuda'
    metrics = {
        'layer': module.layer_idx, 'cpu_share': cpu_share,
        'full_history_tokens': storage.length,
        'selected_tokens': selected_tokens,
        'cpu_tokens': cpu_tokens, 'gpu_tokens': gpu_tokens,
        'gpu_key_tile': key_tile, 'cpu_key_tile': effective_cpu_tile,
        'kv_h2d_bytes': gpu_tokens * payload if on_cuda else 0,
        'query_d2h_bytes': query_bytes if on_cuda and cpu_tokens else 0,
        'partial_h2d_bytes': partial_bytes if on_cuda and cpu_tokens else 0,
        'execution': 'concurrent' if cpu_worker is not None else 'serial', 'compute_dtype': 'float32',
        'storage_dtype': str(storage.latent.dtype),
        'transfer_scope': 'logical_tensor_payload_excludes_indices_and_current_kv_append',
    }
    if balance is not None:
        metrics.update(balance, schedule=schedule)
    if stats is not None:
        stats.append(metrics)
    if selector is not None:
        # Preserve the selector's accounting conventions while distinguishing
        # actual GPU history payload from the complete selected union.
        selector.metrics['layer_decodes'] += 1
        selector.metrics['full_history_tokens'] += storage.length
        selector.metrics['selected_tokens'] += selected_tokens
        selector.metrics['kv_h2d_bytes'] += metrics['kv_h2d_bytes']
        selector.metrics['full_kv_h2d_bytes'] += storage.length * payload if on_cuda else 0
    return result
