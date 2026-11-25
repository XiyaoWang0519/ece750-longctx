"""Exact, bounded-workspace MLA offload for a Kimi Linear capacity pilot.

This is a correctness/capacity reference, not an optimized retrieval backend.
Weights and KDA states stay on the model device. All MLA latents live on CPU;
every causally visible token is visited with an online FP32 softmax reduction.
"""
from types import MethodType
from contextlib import nullcontext

import torch
from torch.nn import functional as F


class CpuLatents:
    def __init__(self, capacity, rank, shared_dim, dtype, pin_memory=False):
        self.latent = torch.empty(capacity, rank, dtype=dtype, device="cpu", pin_memory=pin_memory)
        self.shared = torch.empty(capacity, shared_dim, dtype=dtype, device="cpu", pin_memory=pin_memory)
        self.length = 0

    def append(self, latent, shared):
        if latent.shape[:2] != (1, 1) or shared.shape[:2] != (1, 1):
            raise ValueError("Capacity pilot supports batch one and compressed single-head MLA only")
        n = latent.shape[2]
        end = self.length + n
        if end > self.latent.shape[0] or shared.shape[2] != n:
            raise ValueError("MLA cache capacity exceeded or latent shapes disagree")
        if latent.dtype != self.latent.dtype or shared.dtype != self.shared.dtype:
            raise ValueError("KV dtype conversion is not permitted in the BF16 capacity pilot")
        self.latent[self.length:end].copy_(latent[0, 0].detach(), non_blocking=False)
        self.shared[self.length:end].copy_(shared[0, 0].detach(), non_blocking=False)
        start = self.length
        self.length = end
        return start

    @property
    def allocated_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.latent, self.shared))


def exact_mla_attention(module, query, storage, query_start, query_tile=64, key_tile=8192,
                        diagnostics=None):
    """Query [1,H,Q,D]; expand CPU latent tiles and merge exact softmax sums.

    Floating-point reduction ordering differs from a monolithic SDPA call.
    No token selection, centroid approximation, KV quantization, or weight
    offload is performed. Explicit absolute-position masking handles chunked
    prefill and avoids SDPA's non-square causal-mask alignment ambiguity.
    """
    if query.shape[0] != 1 or query_tile < 1 or key_tile < 1:
        raise ValueError("Expected batch one and positive attention tile sizes")
    _, heads, count, _ = query.shape
    result = query.new_empty(1, heads, count, module.v_head_dim)
    device = query.device
    scope = diagnostics.scope if diagnostics is not None else nullcontext
    for q0 in range(0, count, query_tile):
        q1 = min(count, q0 + query_tile)
        with scope("attention_prepare"):
            q = query[:, :, q0:q1].float()
            q_positions = torch.arange(query_start + q0, query_start + q1, device=device)
            running_max = torch.full((1, heads, q1 - q0, 1), -torch.inf, device=device)
            denominator = torch.zeros_like(running_max)
            numerator = torch.zeros(1, heads, q1 - q0, module.v_head_dim, device=device)
        # No future tile beyond the last query can contribute.
        end = min(storage.length, query_start + q1)
        if end <= key_tile:
            # One bounded tile can use the same BF16 SDPA kernel as native HF.
            # This avoids unnecessary rounding differences in short prompts.
            with scope("kv_h2d"):
                latent = storage.latent[:end].to(device).view(1, 1, end, -1)
                shared = storage.shared[:end].to(device).view(1, 1, end, -1)
                if diagnostics is not None:
                    diagnostics.transfer("h2d", (latent.numel() + shared.numel()) * latent.element_size())
            with scope("mla_expand"):
                keys, values = module.expand_kv(latent, shared)
            with scope("attention_sdpa"):
                visible = torch.arange(end, device=device)[None, :] <= q_positions[:, None]
                result[:, :, q0:q1] = F.scaled_dot_product_attention(
                    query[:, :, q0:q1], keys, values, attn_mask=visible,
                    dropout_p=0.0, scale=module.scaling)
            del latent, shared, keys, values
            continue
        for k0 in range(0, end, key_tile):
            k1 = min(end, k0 + key_tile)
            with scope("kv_h2d"):
                latent = storage.latent[k0:k1].to(device).view(1, 1, k1 - k0, -1)
                shared = storage.shared[k0:k1].to(device).view(1, 1, k1 - k0, -1)
                if diagnostics is not None:
                    diagnostics.transfer("h2d", (latent.numel() + shared.numel()) * latent.element_size())
            with scope("mla_expand"):
                keys, values = module.expand_kv(latent, shared)
            with scope("attention_qk_and_cast"):
                scores = torch.matmul(q, keys.float().transpose(-1, -2)) * module.scaling
            with scope("attention_softmax_merge"):
                key_positions = torch.arange(k0, k1, device=device)
                scores.masked_fill_(key_positions[None, :] > q_positions[:, None], -torch.inf)
                next_max = torch.maximum(running_max, scores.amax(dim=-1, keepdim=True))
                correction = torch.exp(running_max - next_max)
                # First key tile contains key zero, visible to every query.
                probabilities = torch.exp(scores - next_max)
                denominator = denominator * correction + probabilities.sum(dim=-1, keepdim=True)
            with scope("attention_av_and_cast"):
                numerator = numerator * correction + torch.matmul(probabilities, values.float())
            running_max = next_max
            del latent, shared, keys, values, scores, probabilities
        if end == 0:
            raise ValueError("Empty causal key range")
        with scope("attention_finish"):
            result[:, :, q0:q1] = (numerator / denominator).to(query.dtype)
    return result.transpose(1, 2).reshape(1, count, heads * module.v_head_dim).contiguous()


class KimiCapacityOffload:
    """Adapter for the native Transformers KimiLinearAttention implementation."""
    def __init__(self, model, capacity, query_tile=64, key_tile=8192,
                 decode_backend="expanded", history_fraction=1.0, decode_key_tile=32768, selector=None,
                 prefill_backend="reference", split_cpu_share=0.,
                 split_execution="serial", split_worker_cpus=None, split_cpu_key_tile=None,
                 split_schedule="fixed", split_async_merge=False, split_cpu_kernel="torch"):
        if split_schedule not in ("fixed", "two_ended", "two_ended_paced"):
            raise ValueError("Unknown split schedule")
        if split_cpu_kernel not in ("torch", "native"):
            raise ValueError("Unknown split CPU kernel")
        self.split_schedule = split_schedule
        self.split_async_merge = split_async_merge
        self.split_batch_spans = False  # One native call per CPU claim instead of one per run.
        self.split_cpu_kernel = split_cpu_kernel
        self.split_native_cpus = None  # Overrides split_worker_cpus and the team size.
        self.split_native_chunk = None
        self.split_native_workers = {}
        if decode_backend not in ("expanded", "absorbed", "selected", "split") or not 0 < history_fraction <= 1:
            raise ValueError("Unknown decode backend or invalid history fraction")
        if history_fraction != 1 and decode_backend != "absorbed":
            raise ValueError("History selection requires the diagnostic absorbed backend")
        if prefill_backend not in ("reference", "flash_tiled"):
            raise ValueError("Unknown prefill backend")
        self.prefill_backend = prefill_backend
        self.prefill_stats = {}
        self.model = model
        self.capacity = capacity
        self.query_tile = query_tile
        self.key_tile = key_tile
        if decode_key_tile < 1:
            raise ValueError("Decode key tile must be positive")
        if split_cpu_key_tile is not None and (isinstance(split_cpu_key_tile, bool) or split_cpu_key_tile < 1):
            raise ValueError("Split CPU key tile must be positive")
        self.decode_key_tile = decode_key_tile
        self.split_cpu_key_tile = split_cpu_key_tile
        self.diagnostics = None
        self.decode_backend = decode_backend
        self.history_fraction = history_fraction
        self.selection_stats = []
        if not 0 <= split_cpu_share <= 1:
            raise ValueError("Split CPU share must be in [0,1]")
        self.split_cpu_share = split_cpu_share
        self.split_stats = []
        if split_execution not in ('serial', 'concurrent'):
            raise ValueError('Unknown split execution mode')
        self.split_execution = split_execution
        self.split_worker_cpus = split_worker_cpus
        self.split_worker = None
        self.split_observer = None
        self.decode_observer = None  # stage(name, layer) around GPU-only attention in profile rounds.
        self.selector = selector
        if decode_backend == "selected" and selector is None:
            raise ValueError("Selected decode requires a block selector")
        self.stores = {}
        self.originals = {}
        for idx, layer in enumerate(model.model.layers):
            if model.config.layer_types[idx] != "full_attention":
                continue
            module = layer.self_attn
            if not hasattr(module, "expand_kv") or module.q_lora_rank is not None:
                raise TypeError("Expected native Transformers Kimi Linear NoPE MLA")
            self.originals[idx] = module.forward
            module.forward = MethodType(self._make_forward(idx), module)
        if not self.originals:
            raise ValueError("No Kimi MLA layers found")

    def _make_forward(self, idx):
        owner = self

        def forward(module, hidden_states, attention_mask=None, past_key_values=None, **kwargs):
            if attention_mask is not None:
                raise ValueError("Pass explicit mask mapping with None values; adapter applies causal masking")
            batch, count, _ = hidden_states.shape
            if batch != 1 or past_key_values is None:
                raise ValueError("Capacity pilot requires batch one and an explicit recurrent cache")
            scope = owner.diagnostics.scope if owner.diagnostics is not None else nullcontext
            with scope("mla_projection"):
                query = module.q_proj(hidden_states).view(1, count, module.num_heads, module.qk_head_dim)
                query = query.transpose(1, 2)
                compressed = module.kv_a_proj_with_mqa(hidden_states)
                latent, shared = compressed.split([module.kv_lora_rank, module.qk_rope_head_dim], dim=-1)
                latent = module.kv_a_layernorm(latent).view(1, 1, count, module.kv_lora_rank)
                shared = shared.view(1, 1, count, module.qk_rope_head_dim)
            if idx not in owner.stores:
                owner.stores[idx] = CpuLatents(owner.capacity, module.kv_lora_rank,
                                               module.qk_rope_head_dim, latent.dtype,
                                               pin_memory=hidden_states.is_cuda)
            store = owner.stores[idx]
            start = store.length
            positions = kwargs.get("position_ids")
            if positions is not None:
                expected = torch.arange(start, start + count, device=positions.device).view(1, -1)
                if not torch.equal(positions, expected):
                    raise ValueError("Position IDs disagree with offloaded KV history")
            with scope("kv_append_d2h"):
                store.append(latent, shared)
                if owner.selector is not None and owner.selector.track:
                    owner.selector.observe(module, store, latent, shared, start)
                if owner.diagnostics is not None:
                    owner.diagnostics.transfer("d2h", (latent.numel() + shared.numel()) * latent.element_size())
            if count == 1 and owner.decode_backend == "split":
                from kvoffload.kimi_split import split_decode, SplitCPUWorker
                worker = None
                if owner.split_execution == 'concurrent' and owner.split_cpu_kernel == 'native':
                    cpus = owner.split_native_cpus or owner.split_worker_cpus
                    cpus = None if cpus is None else tuple(cpus)  # Part of the cache key.
                    key = (cpus, owner.split_native_chunk)
                    if key not in owner.split_native_workers:
                        threads = len(cpus) if owner.split_native_cpus else torch.get_num_threads()
                        owner.split_native_workers[key] = SplitCPUWorker(
                            cpus, threads, native=True, chunk=owner.split_native_chunk)
                    worker = owner.split_native_workers[key]
                elif owner.split_execution == 'concurrent':
                    if owner.split_worker is None:
                        owner.split_worker = SplitCPUWorker(owner.split_worker_cpus,
                                                            torch.get_num_threads())
                    worker = owner.split_worker
                elif owner.split_cpu_kernel == 'native':
                    raise ValueError("The native CPU kernel needs concurrent split execution")
                schedule = {} if owner.split_schedule == 'fixed' else {'schedule': owner.split_schedule}
                if owner.split_async_merge:
                    schedule['async_merge'] = True
                if owner.split_batch_spans:
                    schedule['batch_spans'] = True
                output = split_decode(module, query, store, owner.decode_key_tile,
                                      owner.split_cpu_share, owner.selector, owner.split_stats,
                                      cpu_worker=worker,
                                      observer=owner.split_observer,
                                      cpu_key_tile=owner.split_cpu_key_tile, **schedule)
            elif count == 1 and owner.decode_backend == "selected":
                output = owner.selector.decode(module, query, store, owner.decode_key_tile)
            elif count == 1 and owner.decode_backend == "absorbed":
                from kvoffload.kimi_latent import absorbed_decode
                observer = owner.decode_observer
                with observer('attention', idx) if observer else nullcontext():
                    output = absorbed_decode(module, query, store, owner.decode_key_tile,
                                             owner.history_fraction, owner.selection_stats)
            elif count > 1 and owner.prefill_backend == "flash_tiled":
                from kvoffload.kimi_prefill import flash_mla_prefill
                output = flash_mla_prefill(module, query, store, start, owner.query_tile, owner.key_tile,
                                          owner.prefill_stats)
            else:
                output = exact_mla_attention(module, query, store, start, owner.query_tile, owner.key_tile,
                                             owner.diagnostics)
            with scope("mla_output_projection"):
                return module.o_proj(output), None

        return forward

    def clear(self):
        self.stores.clear()
        self.prefill_stats.clear()
        self.split_stats.clear()
        if self.selector is not None:
            self.selector.clear()

    def close(self):
        if self.split_worker is not None:
            self.split_worker.close()
            self.split_worker = None
        for worker in self.split_native_workers.values():
            worker.close()
        self.split_native_workers.clear()
        for idx, original in self.originals.items():
            self.model.model.layers[idx].self_attn.forward = original
        self.clear()

    @property
    def length(self):
        lengths = {s.length for s in self.stores.values()}
        if len(lengths) > 1:
            raise RuntimeError(f"MLA layers disagree on cache length: {lengths}")
        return next(iter(lengths), 0)

    @property
    def cpu_allocated_bytes(self):
        return sum(s.allocated_bytes for s in self.stores.values())


def install_fla_kda():
    """Use installed FLA kernels with native HF layer/cache/conv implementations."""
    from fla.ops.kda import chunk_kda, fused_recurrent_kda
    from transformers.models.kimi_linear import modeling_kimi_linear as implementation

    def wrap(kernel):
        def call(query, key, value, g, beta, initial_state=None, output_final_state=True,
                 use_qk_l2norm_in_kernel=False, **kwargs):
            return kernel(q=query, k=key, v=value, g=g, beta=beta.float(),
                          initial_state=initial_state, output_final_state=output_final_state,
                          use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        return call

    implementation.chunk_kimi_delta_attention = wrap(chunk_kda)
    implementation.recurrent_kimi_delta_attention = wrap(fused_recurrent_kda)


def install_reference_kda():
    """Keep CPU-only tests on PyTorch even when CUDA FLA is installed."""
    from transformers.models.kimi_linear import modeling_kimi_linear as implementation
    for name in ("chunk_kimi_delta_attention", "recurrent_kimi_delta_attention",
                 "causal_conv1d_fn", "causal_conv1d_update"):
        function = getattr(implementation, name)
        while hasattr(function, "__wrapped__"):
            function = function.__wrapped__
        setattr(implementation, name, function)
