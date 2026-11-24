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

import torch

from kvoffload.kimi_cpu_attention import (
    merge_partials, partition_positions,
    prepare_absorbed_query, project_latent_output,
)
from kvoffload.kimi_latent import absorbed_decode, iter_gpu_batches
from kvoffload.kimi_selective import SharedBlockSelector


DEFAULT_CPU_KEY_TILE = 4096


class SplitCPUWorker:
    """One bounded, persistent CPU team, shared by successive MLA layers.

    Only CPU tensors enter this thread. The caller completes query D2H before
    submitting, and joins before consuming the partial or mutating the cache.
    Affinity is an explicit experiment setting, not a production default.
    """
    def __init__(self, cpus=None, threads=None):
        def initialize():
            if cpus is not None:
                os.sched_setaffinity(0, set(cpus))
            if threads is not None:
                torch.set_num_threads(threads)
        self.pool = ThreadPoolExecutor(max_workers=1, initializer=initialize,
                                       thread_name_prefix='kimi-mla-cpu')
        self.thread_id = self.pool.submit(threading.get_native_id).result()

    def submit(self, operation):
        @torch.inference_mode()
        def run():
            return operation()
        return self.pool.submit(run)

    def close(self):
        self.pool.shutdown(wait=True)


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


def _partition_partial(q_latent, q_shared, storage, positions, query_positions,
                       scale, key_tile):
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
    ql = q_latent[:, 0].float()
    qs = q_shared[:, 0].float()
    running_max = torch.full((heads, 1), -torch.inf, dtype=torch.float32, device=device)
    denominator = torch.zeros_like(running_max)
    numerator = torch.zeros((heads, rank), dtype=torch.float32, device=device)
    if device.type == 'cuda':
        tile_iter = iter_gpu_batches(storage, _batch_spans(runs, key_tile), device)
    else:
        tile_iter = ((storage.latent[start:stop], storage.shared[start:stop])
                     for start, stop in _tile_spans(runs, key_tile))
    for latent_tile, shared_tile in tile_iter:
        c = latent_tile.float()
        s = shared_tile.float()
        scores = (ql @ c.T + qs @ s.T) * scale
        next_max = torch.maximum(running_max, scores.amax(-1, keepdim=True))
        safe_max = next_max.masked_fill(~torch.isfinite(next_max), 0)
        correction = (running_max - safe_max).exp()
        probability = (scores - safe_max).exp()
        numerator = numerator * correction + probability @ c
        denominator = denominator * correction + probability.sum(-1, keepdim=True)
        running_max = next_max
    valid = denominator > 0
    output = numerator / torch.where(valid, denominator, 1)
    lse = torch.where(valid, running_max + denominator.log(), -torch.inf)
    return output.unsqueeze(1), lse


def _split_attention(module, query, storage, cpu_positions, gpu_positions,
                     cpu_tokens, key_tile, cpu_worker, stage, cpu_key_tile=None):
    effective_cpu_tile = key_tile if cpu_key_tile is None else cpu_key_tile
    with stage('query_absorption'):
        q_latent, q_shared = prepare_absorbed_query(module, query)
    cpu_inputs = None

    def cpu():
        with stage('cpu_partition'):
            return _partition_partial(*cpu_inputs, storage, cpu_positions,
                                      None, module.scaling, effective_cpu_tile)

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
                output, _ = merge_partials(gpu_out, gpu_lse, cpu_out.to(query.device),
                                           cpu_lse.to(query.device))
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
                 cpu_worker=None, observer=None, cpu_key_tile=None):
    """Decode one token over full history or a selector's shared block union.

``cpu_share`` is a fixed load-time setting. A deterministic prefix of the
sorted selected positions is assigned to CPU; it is not an online scheduler.
``key_tile`` controls GPU streaming/compute tiles, while ``cpu_key_tile``
independently bounds CPU tile working sets (defaulting to ``min(key_tile, 4096)``
so large GPU tiles do not thrash CPU caches).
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

    effective_cpu_tile = min(key_tile, DEFAULT_CPU_KEY_TILE) if cpu_key_tile is None else cpu_key_tile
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

    if selected_tokens == storage.length and not cpu_tokens:
        with stage('gpu_partition'), _gpu_storage(storage, query) as gpu_storage:
            result = absorbed_decode(module, query, gpu_storage, key_tile=key_tile)
        query_bytes = partial_bytes = 0
    else:
        result, query_bytes, partial_bytes = _split_attention(
            module, query, storage, cpu_positions, gpu_positions, cpu_tokens,
            key_tile, cpu_worker, stage, cpu_key_tile=effective_cpu_tile)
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
