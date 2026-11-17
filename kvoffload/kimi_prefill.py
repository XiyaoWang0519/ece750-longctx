"""Opt-in tiled FlashAttention prefill; full history, bounded expanded KV.

Past tiles use PyTorch's internal Flash op to obtain output AND natural-log
softmax normalizers. Public SDPA returns output alone, which cannot correctly
merge independent KV tiles. Boundary tiles retain absolute causal masking.
This changes BF16 reduction ordering and needs separate quality validation.
"""
import torch
from torch.nn import functional as F


def _flash_tile(query, key, value, scale):
    if not query.is_cuda or query.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError('Flash prefill requires CUDA FP16/BF16; no silent math fallback')
    if query.shape[-1] != key.shape[-1] or value.shape[-1] > query.shape[-1]:
        raise ValueError('Expected Kimi expanded Q/K width >= V width')
    width = value.shape[-1]
    # Native Kimi Q/K=192, V=128. Equal widths are required by this Flash op.
    padded = F.pad(value, (0, query.shape[-1] - width))
    output, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention.default(
        query.contiguous(), key.contiguous(), padded.contiguous(),
        dropout_p=0.0, is_causal=False, return_debug_mask=False, scale=scale)
    if lse.shape != query.shape[:-1]:
        raise RuntimeError('Unsupported Flash LSE layout; validate installed PyTorch backend')
    return output[..., :width].float(), lse.float()


def _masked_tile(query, key, value, scale, query_start, key_start):
    scores = (query.float() @ key.float().transpose(-1, -2)) * scale
    qpos = torch.arange(query_start, query_start + query.shape[-2], device=query.device)
    kpos = torch.arange(key_start, key_start + key.shape[-2], device=query.device)
    scores.masked_fill_(kpos[None, :] > qpos[:, None], -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    safe = torch.where(torch.isfinite(lse), lse, 0)
    probability = torch.exp(scores - safe[..., None])
    return probability @ value.float(), lse


def merge_partials(output, lse, tile_output, tile_lse):
    combined = torch.logaddexp(lse, tile_lse)
    safe = torch.where(torch.isfinite(combined), combined, 0)
    old_weight = torch.exp(lse - safe)[..., None]
    new_weight = torch.exp(tile_lse - safe)[..., None]
    return output * old_weight + tile_output * new_weight, combined


def flash_mla_prefill(module, query, storage, query_start, query_tile=512,
                      key_tile=4096, stats=None):
    if query.shape[0] != 1 or query_tile < 1 or key_tile < 1:
        raise ValueError('Batch-one prefill requires positive tile sizes')
    if query_start < 0 or query_start + query.shape[2] > storage.length:
        raise ValueError('Query positions must exist in the KV store')
    count = query.shape[2]
    result = query.new_empty(1, module.num_heads, count, module.v_head_dim)
    counters = {'flash_tiles': 0, 'masked_tiles': 0, 'kv_h2d_bytes': 0}
    for q0 in range(0, count, query_tile):
        q1 = min(count, q0 + query_tile)
        q = query[:, :, q0:q1]
        start = query_start + q0
        end = query_start + q1
        output = torch.zeros((*q.shape[:-1], module.v_head_dim), device=q.device, dtype=torch.float32)
        lse = torch.full(q.shape[:-1], -torch.inf, device=q.device, dtype=torch.float32)
        for k0 in range(0, end, key_tile):
            k1 = min(end, k0 + key_tile)
            latent = storage.latent[k0:k1].to(q.device).view(1, 1, k1-k0, -1)
            shared = storage.shared[k0:k1].to(q.device).view(1, 1, k1-k0, -1)
            if q.is_cuda:
                counters['kv_h2d_bytes'] += (latent.numel() + shared.numel()) * latent.element_size()
            keys, values = module.expand_kv(latent, shared)
            if k1 <= start:
                part, part_lse = _flash_tile(q, keys, values, module.scaling)
                counters['flash_tiles'] += 1
            else:
                part, part_lse = _masked_tile(q, keys, values, module.scaling, start, k0)
                counters['masked_tiles'] += 1
            output, lse = merge_partials(output, lse, part, part_lse)
            del latent, shared, keys, values, part, part_lse
        result[:, :, q0:q1] = output.to(query.dtype)
    if stats is not None:
        for name, value in counters.items():
            stats[name] = stats.get(name, 0) + value
    return result.transpose(1, 2).reshape(1, count, module.num_heads * module.v_head_dim).contiguous()
