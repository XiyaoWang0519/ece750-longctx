"""Stage 2, batch-one decode: CPU KV, shared GQA cluster retrieval, optional tail centroids.

Clusters are built once on prompt keys excluding fixed sinks/recent tokens. Generated KV stays
exact. A cluster represents count identical mean keys/values: its logit includes log(count).
Selected clusters are removed from the approximation, so no key is counted twice.
"""
import math
import time
from dataclasses import asdict, dataclass

import torch

from .baselines import OffloadLayer, STATS, _sync, full_attention_layers


@dataclass(frozen=True)
class RetrievalConfig:
    budget: float = 0.05
    cluster_size: int = 16
    iters: int = 10
    sink: int = 4
    recent: int = 64
    seed: int = 0
    storage: str = "indexed"
    cache_tokens: int = 0

    def __post_init__(self):
        if not 0 < self.budget <= 1 or min(self.cluster_size, self.iters) < 1:
            raise ValueError("budget must be in (0,1]; cluster-size and iters must be positive")
        if self.storage not in ("indexed", "packed") or self.cache_tokens < 0:
            raise ValueError("storage must be indexed/packed and cache-tokens nonnegative")
        if self.cache_tokens and self.storage != "packed":
            raise ValueError("GPU cluster cache requires packed storage")
        if min(self.sink, self.recent) < 0:
            raise ValueError("sink/recent must be nonnegative")


def add_retrieval_args(parser):
    parser.add_argument('--budget', type=float, default=0.05)
    parser.add_argument('--cluster-size', type=int, default=16)
    parser.add_argument('--cluster-iters', type=int, default=10)
    parser.add_argument('--sink', type=int, default=4)
    parser.add_argument('--recent', type=int, default=64)
    parser.add_argument('--cluster-seed', type=int, default=0)
    parser.add_argument('--storage', choices=['indexed', 'packed'], default='indexed')
    parser.add_argument('--cache-tokens', type=int, default=0, help='GPU cache token capacity per layer/KV head; packed storage only')


def config_from_args(a):
    return RetrievalConfig(a.budget, a.cluster_size, a.cluster_iters, a.sink, a.recent, a.cluster_seed, a.storage, a.cache_tokens)


def config_record(config):
    return {f'retrieval_{k}': v for k, v in asdict(config).items()}


def reset_retrieval(model):
    for module in model.modules():
        if hasattr(module, '_retrieval'):
            del module._retrieval


class RetrievalLayer(OffloadLayer):
    def __init__(self, keys, values, config, compensate):
        if keys.shape[0] != 1:
            raise ValueError('cluster retrieval supports batch 1 only')
        super().__init__(keys, values, mode='b2')
        self.config, self.compensate = config, compensate
        self.prompt_n = self.n
        n = self.prompt_n
        fixed = torch.zeros(n, dtype=torch.bool)
        fixed[:config.sink] = True
        if config.recent:
            fixed[max(0, n - config.recent):] = True
        self.fixed = fixed.nonzero().flatten()
        mid = (~fixed).nonzero().flatten()
        self.heads = []
        from analysis.kmeans_coverage import kmeans
        # Build one head at a time to bound GPU setup workspace. Assignments stay on CPU.
        for h in range(keys.shape[1]):
            if mid.numel():
                x = keys[0, h].index_select(0, mid.to(keys.device)).float()
                count = max(1, math.ceil(mid.numel() / config.cluster_size))
                cent, assignment = kmeans(x, count, config.iters, config.seed)
                sizes = torch.bincount(assignment, minlength=count)
                sums = torch.zeros_like(cent).index_add_(0, assignment,
                    values[0, h].index_select(0, mid.to(values.device)).float())
                means = sums / sizes[:, None].clamp_min(1)
                self.heads.append((cent, means, sizes, assignment.cpu(), mid))
            else:
                self.heads.append(None)

    def update(self, key_states, value_states, *args, **kwargs):
        if key_states.shape[-2] != 1:
            raise ValueError('cluster retrieval is decode-only')
        _sync(self.device)
        start = time.perf_counter()
        self._append(key_states, value_states)
        _sync(self.device)
        STATS['kv_append'] += (time.perf_counter() - start) * 1000
        # Wrapper consumes this layer directly; never copy the full CPU cache to GPU.
        return self._k[:self.n].permute(1, 2, 0, 3), self._v[:self.n].permute(1, 2, 0, 3)

    def attend(self, query, scale=None):
        if query.shape[0] != 1 or query.shape[2] != 1:
            raise ValueError('cluster retrieval requires batch 1, single-token decode')
        scale = scale if scale is not None else query.shape[-1] ** -0.5
        hkv = len(self.heads)
        groups = query.shape[1] // hkv
        q = query[0, :, 0].float().reshape(hkv, groups, -1)
        outputs = []
        for h, head in enumerate(self.heads):
            _sync(query.device)
            start = time.perf_counter()
            fixed = torch.cat((self.fixed, torch.arange(self.prompt_n, self.n)))
            remaining = None
            if head is None:
                chosen = fixed
            else:
                cent, means, sizes, assignment, mid = head
                # Shared retrieval across a GQA group; budget is per KV head, not per query head.
                logits = (q[h] @ cent.T) * scale
                rank = torch.logsumexp(logits + sizes.clamp_min(1).float().log(), dim=0)
                order = rank.argsort(descending=True)
                need = max(0, math.ceil(self.config.budget * self.n) - fixed.numel())
                if need:
                    cumulative = sizes[order].cumsum(0)
                    take_n = min(order.numel(), int((cumulative < need).sum().item()) + 1)
                    selected = order[:take_n]
                else:
                    selected = order[:0]
                selected_mask = torch.isin(assignment, selected.cpu())
                chosen = torch.cat((fixed, mid[selected_mask]))
                remaining = (sizes > 0) & ~torch.isin(torch.arange(sizes.numel(), device=sizes.device), selected)
            _sync(query.device)
            STATS['retrieve'] += (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            # Gather directly into pinned buffers before H2D; each KV head copied once for its GQA group.
            shape = (chosen.numel(), self._k.shape[-1])
            kg = torch.empty(shape, dtype=self.dtype, pin_memory=self.pin)
            vg = torch.empty_like(kg, pin_memory=self.pin)
            torch.index_select(self._k[:self.n, 0, h], 0, chosen, out=kg)
            torch.index_select(self._v[:self.n, 0, h], 0, chosen, out=vg)
            _sync(query.device)
            STATS['gather'] += (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            k = kg.to(query.device, non_blocking=True)
            v = vg.to(query.device, non_blocking=True)
            _sync(query.device)
            STATS['transfer'] += (time.perf_counter() - start) * 1000
            STATS['transfer_bytes'] += (kg.numel() + vg.numel()) * kg.element_size()
            STATS['selected_keys'] += chosen.numel()
            STATS['available_keys'] += self.n
            start = time.perf_counter()
            exact = (q[h] @ k.float().T) * scale
            vals = v.float()
            if self.compensate and head is not None:
                cent, means, sizes, _, _ = head
                approx = (q[h] @ cent[remaining].T) * scale + sizes[remaining].float().log()
                exact = torch.cat((exact, approx), dim=-1)
                vals = torch.cat((vals, means[remaining]), dim=0)
            outputs.append(torch.softmax(exact, dim=-1) @ vals)
            _sync(query.device)
            STATS['retrieval_attn'] += (time.perf_counter() - start) * 1000
        return torch.stack(outputs).reshape(1, 1, query.shape[1], query.shape[-1]).to(query.dtype)


def install_retrieval(model, cache, method, config=None):
    if method not in ('cluster', 'cluster_centroid'):
        raise ValueError(method)
    config = config or RetrievalConfig()
    reset_retrieval(model)
    indices = full_attention_layers(model)
    for i in indices:
        old = cache.layers[i]
        layer_type = RetrievalLayer
        if config.storage == "packed":
            from .cluster_cache import PackedRetrievalLayer
            layer_type = PackedRetrievalLayer
        layer = layer_type(old.keys, old.values, config, method == 'cluster_centroid')
        cache.layers[i] = layer
        for module in model.modules():
            if hasattr(module, 'k_norm') and getattr(module, 'layer_idx', None) == i:
                module._cpu_attn = False
                module._retrieval = layer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
