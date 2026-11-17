"""Untimed real-model parity between FP32 and lossless compact index storage."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_profile import load_model,affinity_snapshot
from bench.kimi_sim_frozen import restore_prefix,tree_hashes,tensor_hash
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector
from kvoffload.kimi_prefetch import FullHistoryPrefetch
from bench.kimi_paged_index_oracle import PagedFP32IndexOracle


@torch.inference_mode()
def run(a,emit):
    model=load_model(a.model_dir,emit);snapshot=torch.load(a.prefix,weights_only=True)
    assert tree_hashes({k:v for k,v in snapshot.items() if k!='hashes'})==snapshot['hashes']
    n=snapshot['n'];steps=a.steps
    assert 1<=steps<=32 and n+steps<=1048576 and snapshot['ids'].shape[1]>=n+steps
    for state in snapshot['selector'].values():
        for key in ('lo','hi'):state[key]=state[key][:math.ceil((n+steps)/16)].clone()
    inputs=snapshot['ids'][:,n:n+steps].cuda();outputs={};selections={}
    cases=[('selected',.1,0.,False),('split',.1,.25,False),('split',1.,.25,True)]
    reference=a.reference_index
    reference_class=PagedFP32IndexOracle if reference=='fp32_paged' else CapacityMicroBoundSelector
    for mode,cls in [(reference,reference_class),('bf16_exact',CompactCapacityMicroBoundSelector)]:
        selector=cls(n+steps,fraction=.1)
        adapter=KimiCapacityOffload(model,n+steps,decode_backend='split',decode_key_tile=4096,
            selector=selector,split_worker_cpus=(6,7,8,9))
        try:
            for backend,fraction,share,prefetch in cases:
                selector.clear()
                cache=restore_prefix(snapshot,model,adapter,selector)
                adapter.decode_backend=backend;selector.fraction=fraction;adapter.split_cpu_share=share
                adapter.split_execution='concurrent' if backend=='split' else 'serial'
                adapter.decode_key_tile=32768 if backend=='selected' else 4096
                records=[];selector.trace_callback=lambda module,ids,length:records.append((module.layer_idx,length,list(ids)))
                controller=FullHistoryPrefetch(adapter) if prefetch else None
                values=[]
                try:
                    for step in range(steps):
                        value=model(inputs[:,step:step+1],past_key_values=cache,use_cache=True,logits_to_keep=1,
                            position_ids=torch.tensor([[n+step]],device='cuda'),
                            attention_mask={'full_attention':None,'linear_attention':None}).logits
                        values.append(value.cpu())
                finally:
                    if controller:controller.close()
                key=f'{backend}/{fraction}/{share}/{prefetch}';value=torch.cat(values,1)
                assert torch.isfinite(value).all();outputs[mode+'/'+key]=value;selections[mode+'/'+key]=records
                if mode=='bf16_exact':
                    assert torch.equal(value,outputs[reference+'/'+key]),('logit mismatch',key)
                    assert records==selections[reference+'/'+key],('selection mismatch',key)
                emit('parity_case',index_format=mode,case=key,n=n,steps=steps,index_bytes=selector.index_bytes,
                     logits_sha256=tensor_hash(value),selection_records=len(records),matched_fp32=mode=='bf16_exact')
        finally:adapter.close()
    torch.save(outputs,a.output.parent/'index-proof-logits.pt')
    (a.output.parent/'index-proof-selections.json').write_text(json.dumps(selections)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--prefix',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference-index',choices=['fp32','fp32_paged'],default='fp32')
    p.add_argument('--steps',type=int,default=6);a=p.parse_args()
    for tid in affinity_snapshot():os.sched_setaffinity(int(tid),{0,1,2,3})
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    with a.output.open('x') as f:
        def emit(event,**fields):f.write(json.dumps(dict(event=event,time=time.time(),**fields))+'\n');f.flush()
        emit('started',formal_timing=False,args={k:str(v) for k,v in vars(a).items()})
        try:run(a,emit);emit('complete')
        except Exception as error:emit('failed',error=repr(error));raise


if __name__=='__main__':main()
