"""Compressed Kimi MLA partial attention, with an explicit CPU/GPU boundary.

Storage is BF16 or FP32; arithmetic and the returned latent output / natural-log
softmax normalizer are FP32. No expanded per-head history is materialized. Query
absorption and final value projection run on the model device, keeping weights
on GPU when the model is there. CPU workers only need absorbed Q and compressed
history. ``absorbed_partial`` is device-generic to compare the identical
algorithm on CPU and CUDA; it never silently transfers inputs between devices.

Partials must cover disjoint absolute key positions. ``validate_partition``
checks that contract before execution; ``merge_partials`` cannot infer key sets
from output tensors. Empty/all-masked rows are output zero and LSE -inf.
"""
import math
from numbers import Integral

import torch


_FLOAT_DTYPES = (torch.bfloat16, torch.float32)


def _integer(name, value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _positions(name, values, *, device=None, ordered=False):
    if not isinstance(values, torch.Tensor):
        values = list(values)
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in values):
            raise ValueError(f"{name} must contain integer positions")
        values = torch.tensor(values, dtype=torch.long)
    if values.ndim != 1 or values.dtype != torch.long:
        raise ValueError(f"{name} must be a one-dimensional int64 tensor")
    if device is not None and values.device != torch.device(device):
        raise ValueError(f"{name} must be on {device}")
    if bool((values < 0).any()):
        raise ValueError(f"{name} contains negative positions")
    if ordered and values.numel() > 1 and bool((values[1:] <= values[:-1]).any()):
        raise ValueError(f"{name} must be sorted and unique")
    return values


def select_token_positions(history_length, block_ids, block_size,
                           sink_tokens=0, recent_tokens=0):
    """Union selected blocks, sinks and recent tokens into unique CPU positions.

    Block IDs refer to absolute zero-based history blocks. ``None`` selects the
    entire history; an empty list selects only the requested sinks/recent tail.
    The final non-full block is clipped to ``history_length``.
    """
    length = _integer("history_length", history_length)
    size = _integer("block_size", block_size, 1)
    sinks = _integer("sink_tokens", sink_tokens)
    recent = _integer("recent_tokens", recent_tokens)
    if block_ids is None:
        return torch.arange(length, dtype=torch.long)
    blocks = _positions("block_ids", block_ids, device="cpu")
    block_count = (length + size - 1) // size
    if bool((blocks >= block_count).any()):
        raise ValueError("Selected block lies outside the history")
    pieces = [torch.arange(min(sinks, length), dtype=torch.long),
              torch.arange(max(0, length - recent), length, dtype=torch.long)]
    for block in blocks.unique(sorted=True).tolist():
        pieces.append(torch.arange(block * size, min((block + 1) * size, length),
                                   dtype=torch.long))
    return torch.cat(pieces).unique(sorted=True)


def validate_partition(selected, cpu_positions, gpu_positions):
    """Reject duplicated, overlapping, missing or extraneous key positions."""
    selected = _positions("selected", selected, device="cpu", ordered=True)
    cpu = _positions("cpu_positions", cpu_positions, device="cpu", ordered=True)
    gpu = _positions("gpu_positions", gpu_positions, device="cpu", ordered=True)
    combined = torch.cat((cpu, gpu)).sort().values
    if combined.numel() != selected.numel() or not torch.equal(combined, selected):
        raise ValueError("CPU/GPU partitions must cover selected positions exactly once")


def partition_positions(selected, cpu_share):
    """Deterministically assign floor(N*share) selected tokens to CPU.

    This is a fixed partition policy, not a per-token scheduler. Shares zero and
    one are supported, and rounding is explicit. Callers may instead construct
    a different partition and check it with ``validate_partition``.
    """
    selected = _positions("selected", selected, device="cpu", ordered=True)
    if isinstance(cpu_share, bool) or not math.isfinite(cpu_share) or not 0 <= cpu_share <= 1:
        raise ValueError("cpu_share must be finite and in [0, 1]")
    count = math.floor(selected.numel() * cpu_share)
    cpu, gpu = selected[:count].clone(), selected[count:].clone()
    validate_partition(selected, cpu, gpu)
    return cpu, gpu


def prepare_absorbed_query(module, query):
    """Absorb K projection on the model device; return [H,Q,R], [H,Q,S]."""
    heads, rank = module.num_heads, module.kv_lora_rank
    nope, shared_dim = module.qk_nope_head_dim, module.qk_rope_head_dim
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[1] != heads
            or query.shape[2] < 1 or query.shape[3] != nope + shared_dim):
        raise ValueError("query must have shape [1,H,Q,qk_nope_dim+shared_dim]")
    weight = module.kv_b_proj.weight
    if query.device != weight.device or query.dtype not in _FLOAT_DTYPES:
        raise ValueError("query must be BF16/FP32 on the model device")
    weight = weight.reshape(heads, nope + module.v_head_dim, rank)
    q = query[0].float()
    return torch.bmm(q[..., :nope], weight[:, :nope].float()), q[..., nope:]


def project_latent_output(module, latent_output, dtype):
    """Project the already merged latent output once, on the model device."""
    heads, rank = module.num_heads, module.kv_lora_rank
    weight = module.kv_b_proj.weight
    if (latent_output.ndim != 3 or latent_output.shape[0] != heads
            or latent_output.shape[-1] != rank or latent_output.device != weight.device):
        raise ValueError("latent_output must be [H,Q,R] on the model device")
    if latent_output.dtype != torch.float32 or dtype not in _FLOAT_DTYPES:
        raise ValueError("projection requires FP32 latent output and BF16/FP32 result dtype")
    weight = weight.reshape(heads, module.qk_nope_head_dim + module.v_head_dim, rank)
    result = torch.bmm(latent_output, weight[:, module.qk_nope_head_dim:].float().transpose(1, 2))
    return result.transpose(0, 1).reshape(1, latent_output.shape[1], heads * module.v_head_dim).to(dtype)


def absorbed_partial(q_latent, q_shared, latent, shared, key_positions,
                     query_positions, scale, key_tile=4096):
    """Return normalized compressed output [H,Q,R] and per-head LSE [H,Q].

    Inputs: absorbed Q [H,Q,R], shared Q [H,Q,S], compressed history [N,R]
    and [N,S], absolute int64 key [N] / query [Q] positions, positive scale.
    All tensors must reside on one device. Keys must be sorted and unique.
    Causal visibility is key_position <= query_position. Tile conversion from
    BF16 storage to FP32 is part of this call; no permanent FP32 history copy is
    retained. Working storage scales with H*Q*key_tile, never H*N*(K+V).
    """
    tile = _integer("key_tile", key_tile, 1)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if q_latent.ndim != 3 or q_shared.ndim != 3 or latent.ndim != 2 or shared.ndim != 2:
        raise ValueError("Expected Q tensors [H,Q,D] and history tensors [N,D]")
    heads, queries, rank = q_latent.shape
    if (min(heads, queries, rank, q_shared.shape[-1]) < 1
            or q_shared.shape[:2] != (heads, queries)
            or latent.shape[1] != rank or shared.shape != (latent.shape[0], q_shared.shape[-1])):
        raise ValueError("Q/history head, query, rank or shared dimensions disagree")
    device = q_latent.device
    tensors = (q_latent, q_shared, latent, shared)
    if any(t.device != device or t.dtype not in _FLOAT_DTYPES for t in tensors):
        raise ValueError("Q and history must be BF16/FP32 tensors on the same device")
    keys = _positions("key_positions", key_positions, device=device, ordered=True)
    queries_pos = _positions("query_positions", query_positions, device=device)
    if keys.numel() != latent.shape[0] or queries_pos.numel() != queries:
        raise ValueError("Position counts disagree with Q/history lengths")
    ql, qs = q_latent.float(), q_shared.float()
    maximum = torch.full((heads, queries), -torch.inf, dtype=torch.float32, device=device)
    denominator = torch.zeros_like(maximum)
    numerator = torch.zeros((heads, queries, rank), dtype=torch.float32, device=device)
    for start in range(0, latent.shape[0], tile):
        end = min(start + tile, latent.shape[0])
        c, s = latent[start:end].float(), shared[start:end].float()
        scores = (ql @ c.T + qs @ s.T) * scale
        scores.masked_fill_(keys[start:end][None, None, :] > queries_pos[None, :, None], -torch.inf)
        next_max = torch.maximum(maximum, scores.amax(-1))
        safe_max = torch.where(torch.isfinite(next_max), next_max, 0)
        correction = (maximum - safe_max).exp()
        probabilities = (scores - safe_max[..., None]).exp()
        numerator = numerator * correction[..., None] + probabilities @ c
        denominator = denominator * correction + probabilities.sum(-1)
        maximum = next_max
    valid = denominator > 0
    output = numerator / torch.where(valid, denominator, 1)[..., None]
    lse = torch.where(valid, maximum + denominator.log(), -torch.inf)
    return output, lse


def merge_partials(out_a, lse_a, out_b, lse_b):
    """Stable normalized merge; never average independently normalized outputs.

    Each row/head gets independent weights. Max-shifted weights are normalized
    explicitly, avoiding loss of normalization when large finite FP32 LSEs
    cannot represent the added log(2). LSE -inf denotes an empty row. Positive
    infinity / NaN normalizers are invalid and must not come from finite-score
    attention. Caller transfers the CPU partial onto the merge device first.
    """
    if (out_a.ndim < 2 or out_a.shape != out_b.shape
            or lse_a.shape != out_a.shape[:-1] or lse_b.shape != lse_a.shape):
        raise ValueError("Partial outputs/normalizers have incompatible shapes")
    tensors = (out_a, lse_a, out_b, lse_b)
    if any(t.device != out_a.device or t.dtype != torch.float32 for t in tensors):
        raise ValueError("Partials must be FP32 on a common device")
    maximum = torch.maximum(lse_a, lse_b)
    safe_max = torch.where(torch.isfinite(maximum), maximum, 0)
    weight_a, weight_b = (lse_a - safe_max).exp(), (lse_b - safe_max).exp()
    total = weight_a + weight_b
    valid = total > 0
    divisor = torch.where(valid, total, 1)
    # Ignore arbitrary values in empty rows, including an unused NaN payload.
    a = torch.where(torch.isneginf(lse_a)[..., None], 0, out_a)
    b = torch.where(torch.isneginf(lse_b)[..., None], 0, out_b)
    output = a * (weight_a / divisor)[..., None] + b * (weight_b / divisor)[..., None]
    lse = torch.where(valid, maximum + total.log(), -torch.inf)
    return output, lse
