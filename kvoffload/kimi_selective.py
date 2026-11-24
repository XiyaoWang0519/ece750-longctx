"""Shared MLA block selection using GPU coordinate bounds, CPU BF16 KV gather.

Approximate selection, exact absorbed attention over the selected shared union.
The index is built causally at append; decode does not scan CPU historical KV.
Bounds operate in Kimi NoPE latent space, with no expanded historical K/V.
This simple bounding-box selector is a feasibility baseline, not a novelty claim.
"""
from contextlib import nullcontext
import math
from types import SimpleNamespace
import torch
from kvoffload.kimi_latent import absorbed_decode


class SharedBlockSelector:
    def __init__(self, capacity, block_size=128, fraction=.25, sink_blocks=1, recent_blocks=4):
        if capacity < 1 or block_size < 1 or not 0 < fraction <= 1:
            raise ValueError('Invalid selector capacity, block size or fraction')
        self.capacity, self.block_size, self.fraction = capacity, block_size, fraction
        self.sink_blocks, self.recent_blocks = sink_blocks, recent_blocks
        self.track = True
        self.states, self.staging = {}, {}
        self.observer = None  # Optional stage(name, layer) context manager for profile rounds.
        self.reset_metrics()

    def stage(self, name, module):
        return self.observer(name, module.layer_idx) if self.observer else nullcontext()

    def reset_metrics(self):
        self.metrics = {'layer_decodes': 0, 'full_history_tokens': 0,
                        'selected_tokens': 0, 'kv_h2d_bytes': 0, 'full_kv_h2d_bytes': 0,
                        'cpu_gather_bytes': 0, 'index_d2h_bytes': 0}

    def clear(self):
        self.states.clear()
        self.staging.clear()
        self.reset_metrics()

    def observe(self, module, store, latent, shared, start):
        idx = module.layer_idx
        dim = module.kv_lora_rank + module.qk_rope_head_dim
        if idx not in self.states:
            shape = (math.ceil(self.capacity/self.block_size), dim)
            self.states[idx] = {'lo': torch.full(shape, torch.inf, device=latent.device),
                                'hi': torch.full(shape, -torch.inf, device=latent.device),
                                'length': 0}
        st = self.states[idx]
        if start != st['length']:
            raise ValueError('Index history disagrees with KV; restore both before replay')
        data = torch.cat((latent[0, 0], shared[0, 0]), -1).float()
        end = start + len(data)
        for block in range(start//self.block_size, math.ceil(end/self.block_size)):
            left, right = max(start, block*self.block_size), min(end, (block+1)*self.block_size)
            part = data[left-start:right-start]
            st['lo'][block] = torch.minimum(st['lo'][block], part.amin(0))
            st['hi'][block] = torch.maximum(st['hi'][block], part.amax(0))
        st['length'] = end

    def snapshot(self):
        return {i: {'lo': s['lo'].clone(), 'hi': s['hi'].clone(), 'length': s['length']}
                for i, s in self.states.items()}

    def restore(self, snapshot):
        for i, source in snapshot.items():
            self.states[i]['lo'].copy_(source['lo'])
            self.states[i]['hi'].copy_(source['hi'])
            self.states[i]['length'] = source['length']
        self.reset_metrics()

    @property
    def index_bytes(self):
        return sum(s[k].numel()*s[k].element_size() for s in self.states.values() for k in ('lo','hi'))

    def select_blocks(self, module, query, storage):
        st = self.states[module.layer_idx]
        if st['length'] != storage.length:
            raise ValueError('Stale selector index')
        heads, rank = module.num_heads, module.kv_lora_rank
        weight = module.kv_b_proj.weight.view(heads, module.qk_nope_head_dim+module.v_head_dim, rank)
        q = query[0, :, 0].float()
        latent_q = torch.bmm(q[:, None, :module.qk_nope_head_dim],
                             weight[:, :module.qk_nope_head_dim].float()).squeeze(1)
        query_index = torch.cat((latent_q, q[:, module.qk_nope_head_dim:]), -1)
        blocks = math.ceil(storage.length/self.block_size)
        with self.stage('select_score', module):
            # For each head, this bounds every score in each block. Normalize the
            # bound per head before sharing a single fixed block budget across heads.
            score = (query_index.clamp_min(0) @ st['hi'][:blocks].T +
                     query_index.clamp_max(0) @ st['lo'][:blocks].T) * module.scaling
            priority = (score-score.amax(-1, keepdim=True)).amax(0)
            mandatory = sorted(set(range(min(self.sink_blocks, blocks))) |
                               set(range(max(0, blocks-self.recent_blocks), blocks)))
            k = min(blocks, max(len(mandatory), math.ceil(blocks*self.fraction)))
            if mandatory:
                priority[mandatory] = torch.inf
            ranked = priority.topk(k).indices.sort().values
        # This small GPU->CPU index read and Python/CPU packing are deliberately
        # in the measured forward path. No ground-truth answer enters selection.
        with self.stage('select_d2h', module):
            ids = ranked.cpu().tolist()
        self.metrics['index_d2h_bytes'] += k*8
        return ids

    def gather(self, module, storage, ids):
        idx = module.layer_idx
        # Reusable page-locked buffers avoid per-step pinning/allocations. The
        # complete BF16 source cache is untouched, and selected blocks stay shared.
        if idx not in self.staging:
            pin = storage.latent.is_pinned()
            self.staging[idx] = (torch.empty_like(storage.latent, pin_memory=pin),
                                 torch.empty_like(storage.shared, pin_memory=pin))
        latent, shared = self.staging[idx]
        offset = 0
        runs = []
        for block in ids:
            begin, end = block*self.block_size, min(storage.length, (block+1)*self.block_size)
            if runs and runs[-1][1] == begin:
                runs[-1] = (runs[-1][0], end)
            else:
                runs.append((begin,end))
        for begin,end in runs:
            n = end-begin
            latent[offset:offset+n].copy_(storage.latent[begin:end])
            shared[offset:offset+n].copy_(storage.shared[begin:end])
            offset += n
        return SimpleNamespace(latent=latent[:offset], shared=shared[:offset], length=offset)

    def decode(self, module, query, storage, key_tile=32768):
        ids = self.select_blocks(module, query, storage)
        with self.stage('gather', module):
            selected = self.gather(module, storage, ids)
        with self.stage('attention', module):
            output = absorbed_decode(module, query, selected, key_tile=key_tile)
        payload = (module.kv_lora_rank+module.qk_rope_head_dim)*storage.latent.element_size()
        self.metrics['layer_decodes'] += 1
        self.metrics['full_history_tokens'] += storage.length
        self.metrics['selected_tokens'] += selected.length
        self.metrics['kv_h2d_bytes'] += selected.length*payload
        self.metrics['full_kv_h2d_bytes'] += storage.length*payload
        self.metrics['cpu_gather_bytes'] += selected.length*payload
        return output
