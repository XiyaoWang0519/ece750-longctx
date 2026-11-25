"""Bounded FP32 MLA decode with BF16 checkpoint/cache and no history expansion.

Algebraically exact full attention, with different BF16 rounding than expanded
KV. Not a fused native FlashMLA performance claim. Top-k is a full-scan oracle
quality diagnostic, not a deployable selector or throughput result.
"""
import math
import torch


_CUDA_COPY_STREAMS = {}
_PINNED_STAGE_CACHE = {}


def _cuda_copy_stream(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _CUDA_COPY_STREAMS.get(index)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _CUDA_COPY_STREAMS[index] = stream
    return stream


def _pinned_stage_slots(max_tile, rank, shared_dim, dtype, pin):
    """Reuse 2-slot CPU staging tiles to avoid per-layer cudaHostAlloc stalls."""
    key = (rank, shared_dim, dtype, pin)
    cached = _PINNED_STAGE_CACHE.get(key)
    if cached is None or cached[0][0].shape[0] < max_tile:
        cached = [
            (torch.empty((max_tile, rank), dtype=dtype, pin_memory=pin),
             torch.empty((max_tile, shared_dim), dtype=dtype, pin_memory=pin))
            for _ in range(2)
        ]
        _PINNED_STAGE_CACHE[key] = cached
    return cached


_COPIER = None


def set_copier(copier):
    """Pack selected runs with a native thread team (``NativeCpuKernel``), or None for PyTorch."""
    global _COPIER
    _COPIER = copier


def pack_runs(storage, runs, stage_l, stage_s):
    """Copy ``(start, stop)`` runs of the history, in order, to the start of the staging tensors."""
    if _COPIER is not None:
        offset = _COPIER.gather(storage.latent, storage.shared, stage_l, stage_s, runs)
        return stage_l[:offset], stage_s[:offset]
    return _pack_batch_cpu(storage, runs, stage_l, stage_s)


def _pack_batch_cpu(storage, batch, stage_l, stage_s):
    offset = 0
    for start, stop in batch:
        n = stop - start
        stage_l[offset:offset + n].copy_(storage.latent[start:stop])
        stage_s[offset:offset + n].copy_(storage.shared[start:stop])
        offset += n
    return stage_l[:offset], stage_s[:offset]


def iter_gpu_batches(storage, batches, device):
    """Stream tile-sized batches of (latent, shared) onto ``device``.

    Each batch is a non-empty list of ``(start, stop)`` slices. On CPU this
    yields direct views when a batch has one slice. On CUDA with multiple
    batches, H2D copies run on a dedicated copy stream double-buffered against
    compute on the current stream; tiles already on ``device`` (for example
    from cross-layer prefetch) are yielded directly without copying.
    """
    if not batches:
        return
    if device.type != 'cuda':
        for batch in batches:
            if len(batch) == 1:
                start, stop = batch[0]
                yield storage.latent[start:stop], storage.shared[start:stop]
            else:
                yield (
                    torch.cat([storage.latent[a:b] for a, b in batch], dim=0),
                    torch.cat([storage.shared[a:b] for a, b in batch], dim=0),
                )
        return

    if len(batches) == 1:
        batch = batches[0]
        if len(batch) == 1:
            start, stop = batch[0]
            latent = storage.latent[start:stop]
            shared = storage.shared[start:stop]
        else:
            latent = torch.cat([storage.latent[a:b] for a, b in batch], dim=0)
            shared = torch.cat([storage.shared[a:b] for a, b in batch], dim=0)
        if latent.device != device:
            latent = latent.to(device, non_blocking=latent.is_pinned())
        if shared.device != device:
            shared = shared.to(device, non_blocking=shared.is_pinned())
        yield latent, shared
        return

    compute_stream = torch.cuda.current_stream(device)
    copy_stream = _cuda_copy_stream(device)
    copy_stream.wait_stream(compute_stream)
    max_tile = max(sum(stop - start for start, stop in batch) for batch in batches)
    gpu_slots = [None, None]
    cpu_stages = [None, None]
    ready = [torch.cuda.Event(), torch.cuda.Event()]
    consumed = [torch.cuda.Event(), torch.cuda.Event()]
    gpu_used = [False, False]
    stage_used = [False, False]

    def stage(idx, slot):
        batch = batches[idx]
        if len(batch) == 1:
            start, stop = batch[0]
            src_l = storage.latent[start:stop]
            src_s = storage.shared[start:stop]
            if src_l.device == device and src_s.device == device:
                return src_l, src_s, None
            used_cpu_stage = False
        else:
            if stage_used[slot]:
                # Wait only for the prior copy from this CPU staging slot.
                ready[slot].synchronize()
            if cpu_stages[slot] is None:
                a0, b0 = batch[0]
                probe_l = storage.latent[a0:b0]
                probe_s = storage.shared[a0:b0]
                cached = _pinned_stage_slots(
                    max_tile, probe_l.shape[-1], probe_s.shape[-1],
                    probe_l.dtype, probe_l.is_pinned())
                cpu_stages[0], cpu_stages[1] = cached[0], cached[1]
            src_l, src_s = pack_runs(storage, batch, *cpu_stages[slot])
            used_cpu_stage = True

        n = src_l.shape[0]
        if gpu_slots[slot] is None:
            buf_l = torch.empty((max_tile, src_l.shape[-1]), dtype=src_l.dtype, device=device)
            buf_s = torch.empty((max_tile, src_s.shape[-1]), dtype=src_s.dtype, device=device)
            buf_l.record_stream(copy_stream)
            buf_s.record_stream(copy_stream)
            # Ensure copy_stream observes allocation/reuse on compute_stream.
            copy_stream.wait_stream(compute_stream)
            gpu_slots[slot] = (buf_l, buf_s)
        buf_l, buf_s = gpu_slots[slot]
        with torch.cuda.stream(copy_stream):
            if gpu_used[slot]:
                copy_stream.wait_event(consumed[slot])
            if src_l.device == device:
                dst_l = src_l
            else:
                dst_l = buf_l[:n]
                dst_l.copy_(src_l, non_blocking=src_l.is_pinned())
            if src_s.device == device:
                dst_s = src_s
            else:
                dst_s = buf_s[:n]
                dst_s.copy_(src_s, non_blocking=src_s.is_pinned())
            ready[slot].record(copy_stream)
        if used_cpu_stage:
            stage_used[slot] = True
        return dst_l, dst_s, slot

    try:
        current = stage(0, 0)
        for idx in range(len(batches)):
            nxt = stage(idx + 1, (idx + 1) % 2) if idx + 1 < len(batches) else None
            dst_l, dst_s, slot = current
            if slot is not None:
                compute_stream.wait_event(ready[slot])
            yield dst_l, dst_s
            if slot is not None:
                consumed[slot].record(compute_stream)
                gpu_used[slot] = True
            current = nxt
    finally:
        compute_stream.wait_stream(copy_stream)
        for slot in (0, 1):
            if stage_used[slot]:
                ready[slot].synchronize()


def iter_gpu_claims(storage, claim, max_tile, device):
    """Stream tiles from ``claim()`` with at most two tiles in flight.

    CUDA work is queued asynchronously, so claiming ahead of completion would
    let the host take the whole history before the GPU had finished anything.
    The next claim therefore waits for the tile before the one now computing.
    ``claim`` returns a list of ``(start, stop)`` slices, or None when done.
    """
    if device.type != 'cuda':
        while (batch := claim()) is not None:
            yield (torch.cat([storage.latent[a:b] for a, b in batch], dim=0),
                   torch.cat([storage.shared[a:b] for a, b in batch], dim=0))
        return

    batch = claim()
    if batch is None:
        return
    compute_stream = torch.cuda.current_stream(device)
    copy_stream = _cuda_copy_stream(device)
    copy_stream.wait_stream(compute_stream)
    gpu_slots = [None, None]
    cpu_stages = [None, None]
    ready = [torch.cuda.Event(), torch.cuda.Event()]
    consumed = [torch.cuda.Event(), torch.cuda.Event()]
    gpu_used = [False, False]
    stage_used = [False, False]

    def load(batch, slot):
        if len(batch) == 1:
            start, stop = batch[0]
            src_l, src_s = storage.latent[start:stop], storage.shared[start:stop]
        else:
            if stage_used[slot]:
                ready[slot].synchronize()
            if cpu_stages[slot] is None:
                first, last = batch[0]
                probe_l, probe_s = storage.latent[first:last], storage.shared[first:last]
                cpu_stages[0], cpu_stages[1] = _pinned_stage_slots(
                    max_tile, probe_l.shape[-1], probe_s.shape[-1],
                    probe_l.dtype, probe_l.is_pinned())
            src_l, src_s = pack_runs(storage, batch, *cpu_stages[slot])
            stage_used[slot] = True
        if gpu_slots[slot] is None:
            buf_l = torch.empty((max_tile, src_l.shape[-1]), dtype=src_l.dtype, device=device)
            buf_s = torch.empty((max_tile, src_s.shape[-1]), dtype=src_s.dtype, device=device)
            buf_l.record_stream(copy_stream)
            buf_s.record_stream(copy_stream)
            copy_stream.wait_stream(compute_stream)
            gpu_slots[slot] = (buf_l, buf_s)
        n = src_l.shape[0]
        dst_l, dst_s = gpu_slots[slot][0][:n], gpu_slots[slot][1][:n]
        with torch.cuda.stream(copy_stream):
            if gpu_used[slot]:
                copy_stream.wait_event(consumed[slot])
            dst_l.copy_(src_l, non_blocking=src_l.is_pinned())
            dst_s.copy_(src_s, non_blocking=src_s.is_pinned())
            ready[slot].record(copy_stream)
        return dst_l, dst_s

    slot, previous = 0, None
    try:
        loaded = load(batch, slot)
        while True:
            compute_stream.wait_event(ready[slot])
            yield loaded
            consumed[slot].record(compute_stream)
            gpu_used[slot] = True
            if previous is not None:
                consumed[previous].synchronize()
            batch = claim()
            if batch is None:
                break
            previous, slot = slot, 1 - slot
            loaded = load(batch, slot)
    finally:
        compute_stream.wait_stream(copy_stream)
        for index in (0, 1):
            if stage_used[index]:
                ready[index].synchronize()


def absorbed_decode(module, query, storage, key_tile=32768, fraction=1.0, stats=None):
    if query.shape[0] != 1 or query.shape[2] != 1 or storage.length < 1 or key_tile < 1:
        raise ValueError("Absorbed decode requires one query and nonempty history")
    if not 0 < fraction <= 1:
        raise ValueError("History fraction must be in (0,1]")
    if fraction < 1 and storage.length > 32768:
        raise ValueError("Full-score oracle is restricted to <=32768 tokens")
    heads, rank = module.num_heads, module.kv_lora_rank
    # Cast only this layer's projection, not all model weights. No persistent
    # FP32 weight copy and no H x history x expanded-key/value intermediates.
    weight = module.kv_b_proj.weight.view(heads, module.qk_nope_head_dim + module.v_head_dim, rank)
    q = query[0, :, 0].float()
    q_latent = torch.bmm(q[:, None, :module.qk_nope_head_dim],
                         weight[:, :module.qk_nope_head_dim].float()).squeeze(1)
    q_shared = q[:, module.qk_nope_head_dim:]
    device = query.device

    running_max = torch.full((heads, 1), -torch.inf, device=device)
    denominator = torch.zeros_like(running_max)
    numerator = torch.zeros(heads, rank, device=device)
    if fraction == 1.0:
        batches = [[(start, min(storage.length, start + key_tile))]
                   for start in range(0, storage.length, key_tile)]
        for latent_tile, shared_tile in iter_gpu_batches(storage, batches, device):
            c = latent_tile.float()
            shared = shared_tile.float()
            scores = (q_latent @ c.T + q_shared @ shared.T) * module.scaling
            next_max = torch.maximum(running_max, scores.amax(-1, keepdim=True))
            safe_max = next_max.masked_fill(~torch.isfinite(next_max), 0)
            correction = (running_max - safe_max).exp()
            probability = (scores - safe_max).exp()
            numerator = numerator * correction + probability @ c
            denominator = denominator * correction + probability.sum(-1, keepdim=True)
            running_max = next_max
    else:
        def tile(start):
            end = min(storage.length, start + key_tile)
            c = storage.latent[start:end].to(device).float()
            shared = storage.shared[start:end].to(device).float()
            scores = (q_latent @ c.T + q_shared @ shared.T) * module.scaling
            return end, c, scores

        all_scores = torch.empty(heads, storage.length, device=device)
        for start in range(0, storage.length, key_tile):
            end, c, scores = tile(start)
            all_scores[:, start:end] = scores
        k = max(1, math.ceil(storage.length * fraction))
        indices = all_scores.topk(k, dim=-1).indices
        keep = torch.zeros_like(all_scores, dtype=torch.bool).scatter_(1, indices, True)
        if stats is not None:
            mass = all_scores.softmax(-1).masked_fill(~keep, 0).sum(-1)
            stats.append({"layer": module.layer_idx, "history_tokens": storage.length,
                          "per_head_selected_tokens": k,
                          "selected_union_tokens": int(keep.any(0).sum().item()),
                          "retained_mass_mean": float(mass.mean().item()),
                          "retained_mass_min": float(mass.min().item()),
                          "oracle_full_scan": True})
        for start in range(0, storage.length, key_tile):
            end = min(storage.length, start + key_tile)
            c = storage.latent[start:end].to(device).float()
            scores = all_scores[:, start:end].masked_fill(~keep[:, start:end], -torch.inf)
            next_max = torch.maximum(running_max, scores.amax(-1, keepdim=True))
            # Some heads may have no selected entry in an early tile.
            safe_max = next_max.masked_fill(~torch.isfinite(next_max), 0)
            correction = (running_max - safe_max).exp()
            probability = (scores - safe_max).exp()
            numerator = numerator * correction + probability @ c
            denominator = denominator * correction + probability.sum(-1, keepdim=True)
            running_max = next_max
    latent_output = numerator / denominator
    values = torch.bmm(latent_output[:, None],
                       weight[:, module.qk_nope_head_dim:].float().transpose(1, 2)).squeeze(1)
    return values.to(query.dtype).reshape(1, 1, heads * module.v_head_dim)
