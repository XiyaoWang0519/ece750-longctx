"""Single-query (decode) attention over KV that lives in CPU memory.

Used by baseline B3 (all full-attention layers on CPU), by the CPU microbenchmark, and later by the
Stage 3 split: it returns the log-sum-exp so a CPU partial output can be merged with a GPU partial
output (see merge_partial).

Xeon Silver 4114 (Skylake) has no native FP16/BF16 arithmetic, so compute is done in FP32.
"""
import math

import torch


def cpu_decode_attention(q, k, v, return_lse=False, scale=None):
    """q: [Hq, d] (any device/dtype). k, v: [Hkv, n, d] on CPU, ideally float32.
    Returns out [Hq, d] float32 on CPU (and lse [Hq] if requested). GQA: Hq must be a multiple of Hkv."""
    hq, d = q.shape
    hkv, n, _ = k.shape
    g = hq // hkv
    q = q.to("cpu", torch.float32).view(hkv, g, d)
    if k.dtype != torch.float32:  # FP16 storage -> converted every call (slow path, measured separately)
        k, v = k.float(), v.float()
    scale = scale if scale is not None else 1.0 / math.sqrt(d)
    scores = torch.bmm(q, k.transpose(1, 2)) * scale  # [Hkv, g, n]
    lse = torch.logsumexp(scores, dim=-1, keepdim=True)
    out = torch.bmm(torch.exp(scores - lse), v).view(hq, d)
    return (out, lse.view(hq)) if return_lse else out


def merge_partial(out_a, lse_a, out_b, lse_b):
    """Merge two attention outputs computed over disjoint key sets (FlashAttention-style)."""
    lse = torch.logaddexp(lse_a, lse_b)
    return out_a * torch.exp(lse_a - lse)[:, None] + out_b * torch.exp(lse_b - lse)[:, None], lse
