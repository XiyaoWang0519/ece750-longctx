"""Baselines B2 and B3 for Qwen3.5 in Hugging Face Transformers (written against transformers 5.19).

Both start from a normal GPU prefill (same as B1), then move the KV of the full-attention layers to
CPU memory with `offload_full_attention(model, cache, mode)`. The GDN layers and their states are
untouched.

  b2: KV kept in pinned CPU memory (FP16). Every decode step copies the whole cache of each
      full-attention layer back to the GPU, then attention runs on the GPU as usual.
  b3: KV kept in CPU memory as FP32 (the Xeon has no fast FP16 math). Each decode step sends q to the
      CPU, computes attention there (kvoffload/cpu_attention.py), and sends the output back.

How it hooks in: the full-attention entries of the DynamicCache (cache.layers[i], a DynamicLayer) are
replaced by `OffloadLayer`, and the global "sdpa" attention function is wrapped so that layers flagged
`_cpu_attn` take the CPU path. Time spent in transfer / CPU attention is accumulated in `STATS`.
"""
import time
from collections import defaultdict

import torch
from transformers import AttentionInterface
from transformers.cache_utils import DynamicLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from .cpu_attention import cpu_decode_attention

STATS = defaultdict(float)  # milliseconds, reset by the caller each step
CAPTURE = None  # set to a list to record (layer_idx, decode query [Hq, d]) for offline analysis
# Prefill chunks attending to more than this many keys use blockwise_prefill_attention (None = never).
# Transformers' sdpa path repeats K/V to every query head under GQA; on 9B at ~112K keys that is 872 MiB
# per tensor, which is what OOMed the 128K offloaded prefill in round 3.
BLOCKWISE_MIN_KEYS = None


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class OffloadLayer(DynamicLayer):
    def __init__(self, keys=None, values=None, mode="b2"):
        super().__init__()
        assert mode in ("b2", "b3")
        self.mode = mode
        self.n = 0
        self._k = self._v = None
        self.keys = self.values = None  # not used; get_seq_length is overridden
        self.is_initialized = True
        if keys is not None:
            self._append(keys, values, reserve=4096)

    def _setup(self, like):
        self.device = like.device  # the GPU the model runs on
        self.dtype = like.dtype
        self.store_dtype = torch.float32 if self.mode == "b3" else like.dtype
        self.pin = like.device.type == "cuda"

    def set_mode(self, mode):
        """Switch between b2 and b3 after prefill (re-lays out the CPU copy once)."""
        if mode == self.mode:
            return
        k, v = self._prefix(self._k, self.n), self._prefix(self._v, self.n)
        if self.mode == "b2":  # [n, b, h, d] -> [b, h, n, d]
            k, v = k.permute(1, 2, 0, 3), v.permute(1, 2, 0, 3)
        n = self.n
        self.mode, self.n, self._k, self._v = mode, 0, None, None
        self._append(k, v, reserve=4096)
        assert self.n == n

    # Layouts: B3 keeps [b, h, cap, d] so each head's prefix is a strided matrix the CPU bmm reads directly.
    # B2 keeps [cap, b, h, d] so the first n tokens are ONE contiguous pinned block: copying a strided view
    # of a pinned buffer goes through a pageable staging copy and ran at ~2 GB/s in round 1.
    def _seq_dim(self):
        return 0 if self.mode == "b2" else 2

    def _alloc(self, like, cap):
        b, h, _, d = like.shape
        shape = (cap, b, h, d) if self.mode == "b2" else (b, h, cap, d)
        return torch.empty(shape, dtype=self.store_dtype, pin_memory=self.pin)

    def _prefix(self, t, n):
        return t[:n] if self.mode == "b2" else t[:, :, :n]

    def _append(self, k, v, reserve=0):
        if self._k is None:
            self._setup(k)
        q = k.shape[-2]
        sd = self._seq_dim()
        if self._k is None or self.n + q > self._k.shape[sd]:
            cap = max(2 * (self.n + q), self.n + q + reserve)
            nk, nv = self._alloc(k, cap), self._alloc(v, cap)
            if self._k is not None:
                self._prefix(nk, self.n).copy_(self._prefix(self._k, self.n))
                self._prefix(nv, self.n).copy_(self._prefix(self._v, self.n))
            self._k, self._v = nk, nv
        if self.mode == "b2":
            k, v = k.permute(2, 0, 1, 3), v.permute(2, 0, 1, 3)  # [b,h,q,d] -> [q,b,h,d]
            self._k[self.n:self.n + q].copy_(k)
            self._v[self.n:self.n + q].copy_(v)
        else:
            self._k[:, :, self.n:self.n + q].copy_(k)
            self._v[:, :, self.n:self.n + q].copy_(v)
        self.n += q

    def get_seq_length(self):
        return self.n

    def update(self, key_states, value_states, *args, **kwargs):
        if self._k is None:
            self._setup(key_states)
        _sync(self.device)
        t0 = time.perf_counter()
        self._append(key_states, value_states)  # device -> host copy of the new token
        _sync(self.device)
        t1 = time.perf_counter()
        STATS["kv_append"] += (t1 - t0) * 1e3
        if self.mode == "b3":
            return self._prefix(self._k, self.n), self._prefix(self._v, self.n)  # CPU; wrapped attention handles them
        kg = self._k[:self.n].to(self.device, non_blocking=True).permute(1, 2, 0, 3)  # -> [b, h, n, d]
        vg = self._v[:self.n].to(self.device, non_blocking=True).permute(1, 2, 0, 3)
        _sync(self.device)
        STATS["transfer"] += (time.perf_counter() - t1) * 1e3
        return kg, vg


@torch.no_grad()
def blockwise_prefill_attention(query, key, value, scale, block=2048):
    """Causal attention of a prefill chunk against all keys so far, without repeating K/V per query head.
    query [1, Hq, Lq, d]; key/value [1, Hkv, Lk, d] with the chunk's own keys last (batch 1, no padding).
    Runs over key blocks with an online softmax (running max and sum in FP32), so the extra memory is one
    [Hq, Lq, block] score tile. Returns [1, Lq, Hq, d] like sdpa_attention_forward."""
    _, hq, lq, d = query.shape
    hkv, lk = key.shape[1], key.shape[2]
    g = hq // hkv
    q = query[0].reshape(hkv, g * lq, d)  # query heads h*g..h*g+g-1 share KV head h
    qpos = (lk - lq + torch.arange(lq, device=q.device)).repeat(g)  # absolute position of each query row
    m = torch.full((hkv, g * lq, 1), float("-inf"), device=q.device)
    l = torch.zeros_like(m)
    acc = torch.zeros(hkv, g * lq, d, device=q.device)
    for s in range(0, lk, block):
        kb, vb = key[0, :, s:s + block], value[0, :, s:s + block]
        sc = (q @ kb.transpose(1, 2)).float() * scale  # [Hkv, g*Lq, B]
        if s + kb.shape[1] > lk - lq:  # block reaches into the chunk itself: apply the causal mask
            kpos = torch.arange(s, s + kb.shape[1], device=q.device)
            sc.masked_fill_(kpos[None, None, :] > qpos[None, :, None], float("-inf"))
        m_new = torch.maximum(m, sc.amax(-1, keepdim=True))  # finite after block 0 (key 0 is visible to all)
        p = torch.exp(sc - m_new)
        corr = torch.exp(m - m_new)
        l = l * corr + p.sum(-1, keepdim=True)
        acc = acc * corr + p @ vb.float()
        m = m_new
    out = (acc / l).to(query.dtype).view(hkv, g, lq, d).reshape(hq, lq, d)
    return out.transpose(0, 1).unsqueeze(0).contiguous()


def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    if getattr(module, "_retrieval", None) is not None:
        if attention_mask is not None:
            raise ValueError("cluster retrieval requires unpadded decode with no attention mask")
        return module._retrieval.attend(query, scaling), None
    if CAPTURE is not None and query.shape[2] == 1:
        CAPTURE.append((module.layer_idx, query[0, :, 0].float().cpu()))
    if BLOCKWISE_MIN_KEYS is not None and query.shape[2] > 1 and key.shape[2] > BLOCKWISE_MIN_KEYS:
        return blockwise_prefill_attention(query, key, value, scaling), None
    if not getattr(module, "_cpu_attn", False):
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, **kwargs)
    b, hq, qlen, d = query.shape
    assert b == 1 and qlen == 1, "B3 CPU attention is decode-only (batch 1, one query token)"
    _sync(query.device)
    t0 = time.perf_counter()
    out = cpu_decode_attention(query[0, :, 0], key[0], value[0], scale=scaling)  # [Hq, d] on CPU
    out = out.to(query.device, query.dtype, non_blocking=True)
    _sync(query.device)
    STATS["cpu_attn"] += (time.perf_counter() - t0) * 1e3
    return out.view(1, 1, hq, d), None


AttentionInterface.register("sdpa", _attention)  # only changes behaviour for layers flagged _cpu_attn


def full_attention_layers(model):
    cfg = getattr(model.config, "text_config", model.config)
    return [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]


def offloaded_cache(model, mode="b2"):
    """A cache whose full-attention layers live in CPU memory from the first prefill chunk on.
    During prefill each chunk streams that layer's earlier KV back to the GPU (one layer at a time),
    so GPU memory holds the weights, the GDN states and at most one layer's KV. Use it when the whole
    KV does not fit next to the weights (9B at 32K+). Call set_decode_mode() after prefill."""
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    for i in full_attention_layers(model):
        cache.layers[i] = OffloadLayer(mode=mode)
    return cache


def set_decode_mode(model, cache, mode):
    idx = set(full_attention_layers(model))
    for i in idx:
        cache.layers[i].set_mode(mode)
    for m in model.modules():
        if hasattr(m, "k_norm") and getattr(m, "layer_idx", None) in idx:
            m._cpu_attn = mode == "b3"


def offload_full_attention(model, cache, mode):
    """Call once after prefill. Moves full-attention KV to CPU and frees it on the GPU."""
    idx = set(full_attention_layers(model))
    for i in idx:
        old = cache.layers[i]
        cache.layers[i] = OffloadLayer(old.keys, old.values, mode=mode)
        del old
    for m in model.modules():
        if hasattr(m, "k_norm") and getattr(m, "layer_idx", None) in idx:
            m._cpu_attn = mode == "b3"
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return sorted(idx)
