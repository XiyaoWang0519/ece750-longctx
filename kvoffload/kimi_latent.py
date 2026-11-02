"""Bounded FP32 MLA decode with BF16 checkpoint/cache and no history expansion.

Algebraically exact full attention, with different BF16 rounding than expanded
KV. Not a fused native FlashMLA performance claim. Top-k is a full-scan oracle
quality diagnostic, not a deployable selector or throughput result.
"""
import math
import torch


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

    def tile(start):
        end = min(storage.length, start + key_tile)
        c = storage.latent[start:end].to(device).float()
        shared = storage.shared[start:end].to(device).float()
        scores = (q_latent @ c.T + q_shared @ shared.T) * module.scaling
        return end, c, scores

    all_scores, keep = None, None
    if fraction < 1:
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
    running_max = torch.full((heads, 1), -torch.inf, device=device)
    denominator = torch.zeros_like(running_max)
    numerator = torch.zeros(heads, rank, device=device)
    for start in range(0, storage.length, key_tile):
        if all_scores is None:
            end, c, scores = tile(start)
        else:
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
