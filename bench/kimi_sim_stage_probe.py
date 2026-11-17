"""Missing fixed projection/merge costs and actual-adapter stage diagnostics.

Run in its own gpu-submit allocation. Existing kernel code remains unchanged.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import kvoffload.kimi_split as split
from bench.kimi_sim_profile import Timeline,measure_variants,stats,geometry,trace_call
from bench.kimi_split_profile import environment


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(750)
    torch.backends.cuda.matmul.allow_tf32=False
    with a.output.open('x') as f:
        def emit(event,**kw):f.write(json.dumps(dict(event=event,**kw))+'\n');f.flush()
        emit('started',environment=environment('cuda'),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        m=SimpleNamespace(num_heads=32,kv_lora_rank=512,qk_nope_head_dim=128,qk_rope_head_dim=64,v_head_dim=128,layer_idx=0,scaling=192**-.5,
                          kv_b_proj=SimpleNamespace(weight=torch.randn(8192,512,device='cuda').bfloat16()*.04))
        q=torch.randn(1,32,1,192,device='cuda').bfloat16()*.2
        z=torch.randn(32,1,512,device='cuda');la=torch.randn(32,1,device='cuda');zb=z*.8;lb=la+.1
        ops={'query_absorption':lambda:split.prepare_absorbed_query(m,q),
             'value_projection':lambda:split.project_latent_output(m,z,torch.bfloat16),
             'gpu_merge':lambda:split.merge_partials(z,la,zb,lb)}
        data,order=measure_variants(ops,100,10,random.Random(39))
        emit('fixed_costs',samples=data,order=order,summaries={n:stats([x['ms'] for x in rr]) for n,rr in data.items()},
             scope='uninstrumented host wall to CUDA completion; fixed real-model dimensions, includes weight dtype casts')
        store=SimpleNamespace(latent=torch.randn(16384,512).bfloat16().pin_memory(),shared=torch.randn(16384,64).bfloat16().pin_memory(),length=16384)
        originals={n:getattr(split,n) for n in ('prepare_absorbed_query','project_latent_output','_partition_partial','absorbed_partial','merge_partials')}
        for block in (128,4096):
            pos,geom=geometry(16384,block,.1,750)
            for share in (0.,.25,1.):
                expected=split.split_decode(m,q,store,4096,share,selected_positions=pos)
                torch.cuda.synchronize();tl=Timeline()
                def wrap(name):
                    original=originals[name]
                    def call(*args,**kwargs):
                        cuda=args[1].is_cuda if name=='prepare_absorbed_query' else (args[1].is_cuda if name=='project_latent_output' else args[0].is_cuda)
                        with tl.stage(name+('/cuda' if cuda else '/cpu'),cuda):return original(*args,**kwargs)
                    return call
                try:
                    for name in originals:setattr(split,name,wrap(name))
                    actual=split.split_decode(m,q,store,4096,share,selected_positions=pos)
                finally:
                    for name,fn in originals.items():setattr(split,name,fn)
                torch.testing.assert_close(actual,expected,atol=0,rtol=0)
                emit('adapter_timeline',block=block,share=share,geometry=geom,**tl.finish(),
                     note='nested spans overlap; instrumentation overhead present; instrumentation output bit-identical')
        emit('complete')

if __name__=='__main__':main()
