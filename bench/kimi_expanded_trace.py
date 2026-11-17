"""Separate-process CUDA evidence for real cross-layer prefetch; never fit timings."""
import argparse
import gzip
import hashlib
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
from bench.kimi_concurrent import interval_union
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector
from kvoffload.kimi_prefetch import FullHistoryPrefetch,TileCache


@torch.inference_mode()
def run(a,emit):
    model=load_model(a.model_dir,emit);snapshot=torch.load(a.prefix,weights_only=True)
    assert snapshot['hashes']==tree_hashes({k:v for k,v in snapshot.items() if k!='hashes'})
    n=snapshot['n'];ids=snapshot['ids'].cuda()
    for state in snapshot['selector'].values():
        for key in ('lo','hi'):state[key]=state[key][:math.ceil((n+1)/16)].clone()
    cls=CompactCapacityMicroBoundSelector if a.index_format=='bf16_exact' else CapacityMicroBoundSelector
    selector=cls(n+1,fraction=1.)
    adapter=KimiCapacityOffload(model,n+1,selector=selector,decode_backend='split',decode_key_tile=4096,
        split_cpu_share=.25,split_execution='concurrent',split_worker_cpus=(6,7,8,9))
    def forward(cache):
        return model(ids[:,n:n+1],past_key_values=cache,use_cache=True,logits_to_keep=1,
            position_ids=torch.tensor([[n]],device='cuda'),
            attention_mask={'full_attention':None,'linear_attention':None}).logits
    prefetch=None;original=TileCache.schedule
    try:
        baseline=forward(restore_prefix(snapshot,model,adapter,selector)).cpu()
        prefetch=FullHistoryPrefetch(adapter)
        warm=forward(restore_prefix(snapshot,model,adapter,selector)).cpu();assert torch.equal(warm,baseline)
        def marked(cache,store,span):
            layer=next(i for i,s in adapter.stores.items() if s is store)
            with torch.profiler.record_function(f'prefetch_layer_{layer}'):
                return original(cache,store,span)
        TileCache.schedule=marked
        cache=restore_prefix(snapshot,model,adapter,selector);torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            actual=forward(cache);torch.cuda.synchronize()
        assert torch.equal(actual.cpu(),baseline)
        trace=a.output.parent/'resident-prefetch.json.gz';prof.export_chrome_trace(str(trace))
        with gzip.open(trace,'rt') as f:events=json.load(f)['traceEvents']
        copies=[r for r in events if r.get('cat')=='gpu_memcpy' and r.get('ph')=='X']
        kernels=[r for r in events if r.get('cat')=='kernel' and r.get('ph')=='X']
        result=[]
        for marker in [r for r in events if r.get('name','').startswith('prefetch_layer_') and r.get('ph')=='X' and r.get('cat')=='user_annotation']:
            start=marker['ts'];end=start+marker['dur']
            ids_={r.get('args',{}).get('External id') for r in events
                  if r.get('ph')=='X' and r.get('cat')=='cpu_op' and start<=r['ts'] and r['ts']+r['dur']<=end}
            ids_.discard(None)
            matches=[r for r in copies if r.get('args',{}).get('External id') in ids_]
            overlaps=[]
            for copy in matches:
                lo=copy['ts'];hi=lo+copy['dur']
                overlaps.extend((max(lo,k['ts']),min(hi,k['ts']+k['dur'])) for k in kernels
                                if max(lo,k['ts'])<min(hi,k['ts']+k['dur']))
            result.append(dict(layer=marker['name'],gpu_copies=len(matches),
                               actual_kernel_overlap_us=interval_union(overlaps)))
        emit('resident_trace',path=trace.name,sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
             layers=result,total_gpu_memcpy_events=len(copies),logits_sha256=tensor_hash(baseline),bit_equal=True,
             scope='instrumented device overlap only; excluded from latency fitting')
    finally:
        TileCache.schedule=original
        if prefetch:prefetch.close()
        adapter.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--prefix',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--index-format',choices=['fp32','bf16_exact'],default='bf16_exact');a=p.parse_args()
    for tid in affinity_snapshot():os.sched_setaffinity(int(tid),{0,1,2,3})
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    with a.output.open('x') as f:
        def emit(event,**fields):f.write(json.dumps(dict(event=event,time=time.time(),**fields))+'\n');f.flush()
        emit('started',scope='diagnostic profiler process; no accepted clean timing',args={k:str(v) for k,v in vars(a).items()})
        try:run(a,emit);emit('complete')
        except Exception as error:emit('failed',error=repr(error));raise


if __name__=='__main__':main()
