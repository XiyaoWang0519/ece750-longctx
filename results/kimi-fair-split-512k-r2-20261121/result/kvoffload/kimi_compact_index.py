"""Opt-in lossless BF16 storage for bounds derived from BF16 KV.

Scoring still executes the original FP32 implementation. Only the current
MLA layer's bounds are expanded, limiting temporary GPU storage to one layer.
The existing FP32 selector and all production defaults remain unchanged.
"""
import torch
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector


class CompactCapacityMicroBoundSelector(CapacityMicroBoundSelector):
    def promote(self,device):
        if self.device_index:raise ValueError('Device index already allocated')
        states={}
        for idx,state in self.cpu_states.items():
            target={'length':state['length']}
            for key in ('lo','hi'):
                compact=state[key].to(torch.bfloat16)
                if not torch.equal(compact.float(),state[key]):
                    raise ValueError('Bounds are not exactly representable in BF16')
                target[key]=compact.to(device,copy=True)
            states[idx]=target
        self.micro.states=states;self.device_index=True

    def observe(self,module,store,latent,shared,start):
        if latent.dtype!=torch.bfloat16 or shared.dtype!=torch.bfloat16:
            raise ValueError('Lossless compact index requires BF16 KV')
        return super().observe(module,store,latent,shared,start)

    def fine_scores(self,module,query,storage):
        idx=module.layer_idx;compact=self.micro.states[idx]
        expanded={k:v.float() if isinstance(v,torch.Tensor) else v for k,v in compact.items()}
        self.micro.states[idx]=expanded
        try:return super().fine_scores(module,query,storage)
        finally:self.micro.states[idx]=compact

    @property
    def upload_bytes(self):return self.cpu_index_bytes//2
