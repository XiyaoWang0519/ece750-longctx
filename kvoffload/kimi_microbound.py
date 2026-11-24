"""Tighter query-dependent bounds, unchanged shared128-token transfer budget.

Index uses only causally appended latent/shared keys. No text, answer or fact
position is accepted. Max of16-token subblock bounds is an upper bound on each
128-token block's true maximum score, and cannot exceed its coordinate-box
bound. This is a heuristic ranking, not a guarantee of retained attention mass.
"""
import math
import torch
import torch.nn.functional as F
from kvoffload.kimi_selective import SharedBlockSelector


class MicroBoundSelector(SharedBlockSelector):
    def __init__(self,capacity,block_size=128,micro_size=16,**kwargs):
        if block_size % micro_size:raise ValueError('micro_size must divide block_size')
        super().__init__(capacity,block_size=block_size,**kwargs)
        self.micro=SharedBlockSelector(capacity,block_size=micro_size)
        self.mode='fine'
        self.trace_callback=None

    def observe(self,module,store,latent,shared,start):
        super().observe(module,store,latent,shared,start)
        if self.mode=='fine':self.micro.observe(module,store,latent,shared,start)

    def snapshot(self):return {'coarse':super().snapshot(),'micro':self.micro.snapshot()}

    def restore(self,snapshot):
        super().restore(snapshot['coarse']);self.micro.restore(snapshot['micro'])

    def clear(self):
        super().clear();self.micro.clear()

    @property
    def index_bytes(self):return super().index_bytes+self.micro.index_bytes

    def fine_scores(self,module,query,storage):
        st=self.micro.states[module.layer_idx]
        if st['length']!=storage.length:raise ValueError('Stale micro index')
        heads,rank=module.num_heads,module.kv_lora_rank
        weight=module.kv_b_proj.weight.view(heads,module.qk_nope_head_dim+module.v_head_dim,rank)
        q=query[0,:,0].float()
        latent_q=torch.bmm(q[:,None,:module.qk_nope_head_dim],weight[:,:module.qk_nope_head_dim].float()).squeeze(1)
        qindex=torch.cat((latent_q,q[:,module.qk_nope_head_dim:]),-1)
        micros=math.ceil(storage.length/self.micro.block_size)
        upper=(qindex.clamp_min(0)@st['hi'][:micros].T+qindex.clamp_max(0)@st['lo'][:micros].T)*module.scaling
        group=self.block_size//self.micro.block_size
        upper=F.pad(upper,(0,(-micros)%group),value=-torch.inf)
        return upper.reshape(heads,-1,group).amax(-1)

    def select_blocks(self,module,query,storage):
        if self.mode=='old':ids=super().select_blocks(module,query,storage)
        else:
            with self.stage('select_score',module):
                score=self.fine_scores(module,query,storage)
                priority=(score-score.amax(-1,keepdim=True)).amax(0)
                blocks=score.shape[-1]
                mandatory=sorted(set(range(min(self.sink_blocks,blocks)))|set(range(max(0,blocks-self.recent_blocks),blocks)))
                k=min(blocks,max(len(mandatory),math.ceil(blocks*self.fraction)))
                if mandatory:priority[mandatory]=torch.inf
                ranked=priority.topk(k).indices.sort().values
            with self.stage('select_d2h',module):ids=ranked.cpu().tolist()
            self.metrics['index_d2h_bytes']+=k*8
        if self.trace_callback is not None:self.trace_callback(module,ids,storage.length)
        return ids
