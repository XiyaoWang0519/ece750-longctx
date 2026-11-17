"""Untimed FP32 numerical oracle when all-layer FP32 residency exceeds VRAM.

CPU bounds are updated from the actual appended BF16 KV. Only the current
layer's FP32 index is uploaded for the original scoring operation. This is
an oracle for compact-index parity, not a profiled scheduling candidate.
"""
import torch
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector


class PagedFP32IndexOracle(CapacityMicroBoundSelector):
    def promote(self,device):
        if self.device_index:raise ValueError('Device index already allocated')
        self.device_index=True

    def observe(self,module,store,latent,shared,start):
        self.device_index=False
        try:return super().observe(module,store,latent,shared,start)
        finally:self.device_index=True

    def fine_scores(self,module,query,storage):
        idx=module.layer_idx;state=self.cpu_states[idx]
        self.micro.states[idx]={k:v.to(query.device,copy=True) if isinstance(v,torch.Tensor) else v for k,v in state.items()}
        try:return super().fine_scores(module,query,storage)
        finally:self.micro.states.clear()

    def restore_device_index(self):
        raise RuntimeError('Paged oracle requires fresh CPU bounds for each replay')
