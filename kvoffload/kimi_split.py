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
    absorbed_partial, merge_partials, partition_positions,
    prepare_absorbed_query, project_latent_output, select_token_positions,
    validate_partition,
)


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


def _runs(positions):
    """Yield contiguous absolute ranges without copying compressed KV."""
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


def _partition_partial(q_latent, q_shared, storage, positions, query_positions,
                       scale, key_tile):
    output = torch.zeros_like(q_latent, dtype=torch.float32)
    lse = torch.full(q_latent.shape[:-1], -torch.inf, dtype=torch.float32,
                     device=q_latent.device)
    for begin, end in _runs(positions):
        for start in range(begin, end, key_tile):
            stop = min(end, start + key_tile)
            # On CPU these are views. On CUDA only this bounded tile moves.
            latent = storage.latent[start:stop].to(q_latent.device)
            shared = storage.shared[start:stop].to(q_latent.device)
            key_positions = torch.arange(start, stop, device=q_latent.device)
            part, part_lse = absorbed_partial(
                q_latent, q_shared, latent, shared, key_positions,
                query_positions, scale, key_tile=key_tile)
            output, lse = merge_partials(output, lse, part, part_lse)
    return output, lse


def split_decode(module, query, storage, key_tile=4096, cpu_share=0.,
                 selector=None, stats=None, selected_positions=None,
                 cpu_worker=None, observer=None):
    """Decode one token over full history or a selector's shared block union.

``cpu_share`` is a fixed load-time setting. A deterministic prefix of the
sorted selected positions is assigned to CPU; it is not an online scheduler.
``selected_positions`` optionally supplies a sorted unique CPU int64 target
set for component validation. A selector already includes its sink/recent
blocks; the union helper deduplicates repeated block IDs and clips the tail.
"""
    if query.ndim != 4 or query.shape[0] != 1 or query.shape[2] != 1:
        raise ValueError("Split decode requires batch one and one query")
    if storage.length < 1 or key_tile < 1:
        raise ValueError("Split decode requires nonempty history and positive key tile")
    if storage.latent.device.type != 'cpu' or storage.shared.device.type != 'cpu':
        raise ValueError("Split decode history must remain on CPU")
    if not math.isfinite(cpu_share) or not 0 <= cpu_share <= 1:
        raise ValueError("CPU share must be finite and in [0,1]")
    if selector is not None and selected_positions is not None:
        raise ValueError("Use either selector or explicit selected positions")
    if selected_positions is None:
        if selector is None:
            selected_positions = torch.arange(storage.length, dtype=torch.long)
        else:
            blocks = selector.select_blocks(module, query, storage)
            selected_positions = select_token_positions(storage.length, blocks,
                                                        selector.block_size)
    if selected_positions.numel() == 0:
        raise ValueError("Split decode target cannot be empty")
    if int(selected_positions.max()) >= storage.length:
        raise ValueError("Selected position exceeds populated history")
    cpu_positions, gpu_positions = partition_positions(selected_positions, cpu_share)
    validate_partition(selected_positions, cpu_positions, gpu_positions)
    def stage(name):
        return observer(name, module.layer_idx) if observer else nullcontext()
    with stage('query_absorption'):
        q_latent, q_shared = prepare_absorbed_query(module, query)
    q_position = torch.tensor([storage.length - 1], device=query.device)
    cpu_inputs = None
    def cpu():
        with stage('cpu_partition'):
            return _partition_partial(*cpu_inputs, storage, cpu_positions,
                                      torch.tensor([storage.length - 1]),
                                      module.scaling, key_tile)
    future = None
    if cpu_worker is not None and cpu_positions.numel():
        with stage('query_d2h'):
            cpu_inputs = (q_latent.cpu(), q_shared.cpu())
        future = cpu_worker.submit(cpu)
    # Join even on GPU failure: the caller may then restore/release storage.
    try:
        with stage('gpu_partition'):
            gpu_out, gpu_lse = _partition_partial(
                q_latent, q_shared, storage, gpu_positions, q_position,
                module.scaling, key_tile)
        if cpu_positions.numel():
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
    payload = (storage.latent.shape[-1] + storage.shared.shape[-1]) * storage.latent.element_size()
    on_cuda = query.device.type == 'cuda'
    cpu_active = bool(cpu_positions.numel())
    metrics = {
        'layer': module.layer_idx, 'cpu_share': cpu_share,
        'full_history_tokens': storage.length,
        'selected_tokens': selected_positions.numel(),
        'cpu_tokens': cpu_positions.numel(), 'gpu_tokens': gpu_positions.numel(),
        'kv_h2d_bytes': int(gpu_positions.numel() * payload) if on_cuda else 0,
        'query_d2h_bytes': int((q_latent.numel() + q_shared.numel()) * 4) if on_cuda and cpu_active else 0,
        'partial_h2d_bytes': int((output.numel() + gpu_lse.numel()) * 4) if on_cuda and cpu_active else 0,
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
        selector.metrics['selected_tokens'] += selected_positions.numel()
        selector.metrics['kv_h2d_bytes'] += metrics['kv_h2d_bytes']
        selector.metrics['full_kv_h2d_bytes'] += storage.length * payload if on_cuda else 0
    return result
