"""Packed immutable prompt clusters and a token-bounded GPU LRU cache.

Prompt clusters are immutable; generated KV stays in the exact recent buffer. Cache entries
own their tensors, so evicting a cluster releases its storage rather than retaining a batched base.
"""
from collections import OrderedDict
import math
import time

import torch

from .baselines import STATS, _sync
from .retrieval import RetrievalLayer


class ClusterCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tokens = 0
        self.entries = OrderedDict()

    def get(self, cluster):
        result = self.entries.get(cluster)
        if result is not None:
            self.entries.move_to_end(cluster)
        return result

    def put(self, cluster, key, value):
        n = key.shape[0]
        if n > self.capacity or not self.capacity:
            STATS['cache_bypass_clusters'] += 1
            return
        if cluster in self.entries:
            return
        while self.tokens + n > self.capacity:
            _, (old_key, _) = self.entries.popitem(last=False)
            self.tokens -= old_key.shape[0]
            STATS['cache_evicted_clusters'] += 1
        # Independent allocation: a view would retain the entire batch of cache misses.
        self.entries[cluster] = (key.clone(), value.clone())
        self.tokens += n


class PackedRetrievalLayer(RetrievalLayer):
    def __init__(self, keys, values, config, compensate):
        super().__init__(keys, values, config, compensate)
        self.packed = []
        for h, head in enumerate(self.heads):
            if head is None:
                self.packed.append(None)
                continue
            cent, means, sizes, assignment, mid = head
            order = mid[assignment.argsort(stable=True)]
            sizes_cpu = sizes.cpu()
            offsets = torch.cat((torch.zeros(1, dtype=torch.long), sizes_cpu.cumsum(0))).tolist()
            pk = torch.empty((order.numel(), keys.shape[-1]), dtype=self.dtype, pin_memory=self.pin)
            pv = torch.empty_like(pk, pin_memory=self.pin)
            torch.index_select(self._k[:self.prompt_n, 0, h], 0, order, out=pk)
            torch.index_select(self._v[:self.prompt_n, 0, h], 0, order, out=pv)
            self.packed.append((cent, means, sizes, offsets, pk, pv))
        self.caches = [ClusterCache(config.cache_tokens) for _ in self.heads]
        cap = max(self.fixed.numel() + 256, 256)
        self.tail_n = self.fixed.numel()
        self.tail_k = torch.empty((keys.shape[1], cap, keys.shape[-1]), dtype=self.dtype, pin_memory=self.pin)
        self.tail_v = torch.empty_like(self.tail_k, pin_memory=self.pin)
        for h in range(keys.shape[1]):
            self.tail_k[h, :self.tail_n].copy_(self._k[self.fixed, 0, h])
            self.tail_v[h, :self.tail_n].copy_(self._v[self.fixed, 0, h])
        # Release token-order prompt storage and per-token assignment metadata.
        self._k = self._v = None
        self.heads = None

    def update(self, key_states, value_states, *args, **kwargs):
        if key_states.shape[0] != 1 or key_states.shape[-2] != 1:
            raise ValueError('packed retrieval requires batch 1, single-token decode')
        _sync(self.device)
        start = time.perf_counter()
        if self.tail_n == self.tail_k.shape[1]:
            shape = (self.tail_k.shape[0], 2 * self.tail_k.shape[1], self.tail_k.shape[2])
            nk = torch.empty(shape, dtype=self.dtype, pin_memory=self.pin)
            nv = torch.empty_like(nk, pin_memory=self.pin)
            nk[:, :self.tail_n].copy_(self.tail_k)
            nv[:, :self.tail_n].copy_(self.tail_v)
            self.tail_k, self.tail_v = nk, nv
        self.tail_k[:, self.tail_n].copy_(key_states[0, :, 0])
        self.tail_v[:, self.tail_n].copy_(value_states[0, :, 0])
        self.tail_n += 1
        self.n += 1
        _sync(self.device)
        STATS['kv_append'] += (time.perf_counter() - start) * 1000
        # Attention hook consumes packed storage directly; model mask sizes use logical self.n.
        return self.tail_k[:, :self.tail_n].unsqueeze(0), self.tail_v[:, :self.tail_n].unsqueeze(0)

    def _fetch(self, h, selected):
        head = self.packed[h]
        cache = self.caches[h]
        start = time.perf_counter()
        hits, misses = {}, []
        for cluster in selected:
            lo, hi = head[3][cluster:cluster + 2]
            n = hi - lo
            STATS['cache_request_clusters'] += 1
            STATS['cache_request_tokens'] += n
            hit = cache.get(cluster) if cache.capacity else None
            if hit is None:
                misses.append(cluster)
            else:
                hits[cluster] = hit
                STATS['cache_hit_clusters'] += 1
                STATS['cache_hit_tokens'] += n
        miss_n = sum(head[3][c + 1] - head[3][c] for c in misses) if head else 0
        shape = (self.tail_n + miss_n, self.tail_k.shape[-1])
        kg = torch.empty(shape, dtype=self.dtype, pin_memory=self.pin)
        vg = torch.empty_like(kg, pin_memory=self.pin)
        kg[:self.tail_n].copy_(self.tail_k[h, :self.tail_n])
        vg[:self.tail_n].copy_(self.tail_v[h, :self.tail_n])
        positions = {}
        pos = self.tail_n
        for cluster in misses:
            lo, hi = head[3][cluster:cluster + 2]
            n = hi - lo
            kg[pos:pos + n].copy_(head[4][lo:hi])
            vg[pos:pos + n].copy_(head[5][lo:hi])
            positions[cluster] = (pos, pos + n)
            pos += n
        STATS['gather'] += (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        k, v = kg.to(self.device, non_blocking=True), vg.to(self.device, non_blocking=True)
        _sync(self.device)
        STATS['transfer'] += (time.perf_counter() - start) * 1000
        STATS['transfer_bytes'] += (kg.numel() + vg.numel()) * kg.element_size()
        start = time.perf_counter()
        if cache.capacity:
            blocks_k, blocks_v = [k[:self.tail_n]], [v[:self.tail_n]]
            # Lookups were completed before eviction: requested hits remain valid in these local refs.
            for cluster in selected:
                if cluster in hits:
                    ck, cv = hits[cluster]
                else:
                    lo, hi = positions[cluster]
                    ck, cv = k[lo:hi], v[lo:hi]
                    cache.put(cluster, ck, cv)
                blocks_k.append(ck)
                blocks_v.append(cv)
            k, v = torch.cat(blocks_k), torch.cat(blocks_v)
        _sync(self.device)
        STATS['cache_update'] += (time.perf_counter() - start) * 1000
        STATS['cache_resident_bytes'] += cache.tokens * self.tail_k.shape[-1] * self.tail_k.element_size() * 2
        assert cache.tokens <= cache.capacity
        return k, v

    def attend(self, query, scale=None):
        if query.shape[0] != 1 or query.shape[2] != 1:
            raise ValueError('packed retrieval requires batch 1, single-token decode')
        scale = scale if scale is not None else query.shape[-1] ** -.5
        hkv = len(self.packed)
        q = query[0, :, 0].float().reshape(hkv, query.shape[1] // hkv, -1)
        outputs = []
        for h, head in enumerate(self.packed):
            _sync(self.device)
            start = time.perf_counter()
            selected, remaining = [], None
            if head is not None:
                cent, means, sizes, offsets, _, _ = head
                rank = torch.logsumexp((q[h] @ cent.T) * scale + sizes.clamp_min(1).float().log(), dim=0)
                order = rank.argsort(descending=True)
                need = max(0, math.ceil(self.config.budget * self.n) - self.tail_n)
                if need:
                    take_n = min(order.numel(), int((sizes[order].cumsum(0) < need).sum().item()) + 1)
                    chosen = order[:take_n]
                else:
                    chosen = order[:0]
                selected = chosen.tolist()  # only O(number of selected clusters), no full token-assignment scan
                remaining = sizes > 0
                remaining = remaining.clone()
                remaining[chosen] = False
                exact_n = self.tail_n + sum(offsets[c + 1] - offsets[c] for c in selected)
            else:
                exact_n = self.tail_n
            _sync(self.device)
            STATS['retrieve'] += (time.perf_counter() - start) * 1000
            k, v = self._fetch(h, selected)
            STATS['selected_keys'] += exact_n
            STATS['available_keys'] += self.n
            start = time.perf_counter()
            scores = (q[h] @ k.float().T) * scale
            vals = v.float()
            if self.compensate and head is not None:
                cent, means, sizes, _, _, _ = head
                approx = (q[h] @ cent[remaining].T) * scale + sizes[remaining].float().log()
                scores = torch.cat((scores, approx), -1)
                vals = torch.cat((vals, means[remaining]), 0)
            outputs.append(torch.softmax(scores, -1) @ vals)
            _sync(self.device)
            STATS['retrieval_attn'] += (time.perf_counter() - start) * 1000
        return torch.stack(outputs).reshape(1, 1, query.shape[1], query.shape[-1]).to(query.dtype)
