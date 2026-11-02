"""Same fine16 ranking with CPU prefill index construction, no unused coarse box.

Immutable prefix bounds stay on CPU for resets. Only one device index exists;
no2GiB GPU snapshot is allocated. Decoding uses exactly MicroBoundSelector's
fine scores/selection and inherited fine-index append, without coarse upkeep.
"""
import math
import torch
from kvoffload.kimi_microbound import MicroBoundSelector


class CapacityMicroBoundSelector(MicroBoundSelector):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cpu_states={};self.device_index=False

    def observe(self,module,store,latent,shared,start):
        if self.device_index:
            self.micro.observe(module,store,latent,shared,start)
            return
        idx=module.layer_idx;size=self.micro.block_size
        if idx not in self.cpu_states:
            shape=(math.ceil(self.capacity/size),module.kv_lora_rank+module.qk_rope_head_dim)
            self.cpu_states[idx]={'lo':torch.full(shape,torch.inf),'hi':torch.full(shape,-torch.inf),'length':0}
        st=self.cpu_states[idx]
        if start!=st['length']:raise ValueError('Stale CPU prefix index')
        end=store.length
        # CpuLatents.append has already stored the actual BF16 keys. Min/max of
        # exactly represented BF16->FP32 values is identical on CPU and GPU.
        data=torch.cat((store.latent[start:end],store.shared[start:end]),-1).float()
        left=min(end,math.ceil(start/size)*size);right=max(left,end//size*size)
        if right>left:
            groups=data[left-start:right-start].reshape(-1,size,data.shape[-1])
            st['lo'][left//size:right//size]=groups.amin(1)
            st['hi'][left//size:right//size]=groups.amax(1)
        for a,z in ((start,left),(right,end)):
            if z>a:
                part=data[a-start:z-start];block=a//size
                st['lo'][block]=torch.minimum(st['lo'][block],part.amin(0))
                st['hi'][block]=torch.maximum(st['hi'][block],part.amax(0))
        st['length']=end

    def promote(self,device):
        if self.device_index:raise ValueError('Device index already allocated')
        self.micro.states={i:{'lo':s['lo'].to(device,copy=True),'hi':s['hi'].to(device,copy=True),'length':s['length']} for i,s in self.cpu_states.items()}
        self.device_index=True

    def restore_device_index(self):
        if not self.device_index:raise ValueError('No promoted index')
        for i,s in self.cpu_states.items():
            for k in ('lo','hi'):self.micro.states[i][k].copy_(s[k])
            self.micro.states[i]['length']=s['length']
        self.reset_metrics()

    def reset_cpu_prefix(self,length):
        if length%self.micro.block_size:raise ValueError('Common prefix must align to16tokens')
        self.micro.states.clear();self.device_index=False
        for st in self.cpu_states.values():
            if st['length']<length:raise ValueError('Prefix exceeds index history')
            st['lo'][length//self.micro.block_size:]=torch.inf
            st['hi'][length//self.micro.block_size:]=-torch.inf
            st['length']=length
        self.reset_metrics()

    def clear(self):
        super().clear();self.cpu_states.clear();self.device_index=False

    @property
    def cpu_index_bytes(self):
        return sum(st[k].numel()*st[k].element_size() for st in self.cpu_states.values() for k in ('lo','hi'))
