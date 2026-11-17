"""Resident-model concurrent split: calibration then sealed blind evaluation."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_frozen import (freeze_prefix, restore_prefix, tree_hashes,
                                    tensor_hash, compare, geometry)
from bench.kimi_sim_profile import load_model, sample, affinity_snapshot
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_cpu_attention import select_token_positions
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector

TRAIN = [('train4k',4096),('train16k',16384),('train32k',32768),('train128k',131072)]
HOLD = [('hold24k',24576),('hold96k',98304)]
TRAIN_SHARES = (0.,.25,.5,.75,1.)
HOLD_SHARES = (0.,.125,.25,.375,.5,.625,.75,.875,1.)


class Spans:
    def __init__(self): self.rows=[]
    @contextmanager
    def __call__(self, name, layer):
        start=time.time_ns(); cpu=time.thread_time_ns()
        try: yield
        finally:
            self.rows.append(dict(name=name,layer=layer,start_ns=start,end_ns=time.time_ns(),
                                  thread_cpu_ns=time.thread_time_ns()-cpu,tid=threading.get_native_id()))


def check_affinity():
    masks=affinity_snapshot(); groups={tuple(v) for v in masks.values()}
    assert groups <= {(0,1,2,3),(6,7,8,9)}, masks
    assert sum(v==[0,1,2,3] for v in masks.values())>=4, masks
    assert sum(v==[6,7,8,9] for v in masks.values())>=4, masks
    return masks


def variants(shares):
    return [(f,s,e) for f in (.1,1.) for s in shares for e in ('serial','concurrent')]


def key(v): return '/'.join(map(str,v))


@torch.inference_mode()
def capture_hold(args, emit, model, name, n):
    from transformers import AutoTokenizer
    from transformers.cache_utils import DynamicCache
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,trust_remote_code=True)
    if name=='hold24k':
        text='\n'.join(f'Station {i%97} observation {i}: pressure {1000+i%37}; '
                       f'calibration {i*23%997}; reagent R{i%43}; compare archive {max(0,i-17)}; '
                       f'operator signed the measurement and saved sample {i*7%619}.' for i in range(9000))
    else:
        text=args.corpus.read_text()[1100000:1100000+8*(n+32)]
    tokens=tokenizer.encode(text,add_special_tokens=False)[:n+32]
    assert len(tokens)==n+32
    ids=torch.tensor(tokens,device='cuda')[None]
    selector=CapacityMicroBoundSelector(n+32,fraction=.1)
    adapter=KimiCapacityOffload(model,n+32,query_tile=256,key_tile=4096,
                              decode_backend='split',decode_key_tile=4096,selector=selector)
    cache=DynamicCache(config=model.config)
    try:
        for a in range(0,n,512):
            model(ids[:,a:a+512],past_key_values=cache,use_cache=True,logits_to_keep=1,
                  position_ids=torch.arange(a,a+512,device='cuda')[None],
                  attention_mask={'full_attention':None,'linear_attention':None})
        torch.cuda.synchronize()
        snapshot=freeze_prefix(cache,adapter,selector,ids,n)
        snapshot['hashes']=tree_hashes(snapshot)
        path=args.artifacts/(name+'-prefix.pt'); torch.save(snapshot,path)
        emit('holdout_captured',workload=name,n=n,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             hashes=snapshot['hashes'],decode_timing_collected=False)
    finally: adapter.close()
    del snapshot,cache; torch.cuda.empty_cache()


def interval_union(intervals):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]: out[-1][1]=max(b,out[-1][1])
        else: out.append([a,b])
    return sum(b-a for a,b in out)


def save_trace(operation, adapter, path):
    spans=Spans(); adapter.split_observer=spans
    torch.cuda.synchronize()
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            operation(); torch.cuda.synchronize()
        prof.export_chrome_trace(str(path))
    finally: adapter.split_observer=None
    with gzip.open(path,'rt') as f: data=json.load(f)
    base=data['baseTimeNanoseconds']; kernels=[r for r in data['traceEvents'] if r.get('cat')=='kernel' and r.get('ph')=='X']
    overlaps=[]
    for span in spans.rows:
        start=(span['start_ns']-base)/1000; end=(span['end_ns']-base)/1000
        data['traceEvents'].append(dict(ph='X',cat='split_host',name=span['name'],
                                       ts=start,dur=end-start,pid=os.getpid(),tid=span['tid'],
                                       args={'layer':span['layer'],'thread_cpu_ns':span['thread_cpu_ns']}))
        if span['name']=='cpu_partition':
            intersections=[(max(start,r['ts']),min(end,r['ts']+r['dur'])) for r in kernels
                           if max(start,r['ts'])<min(end,r['ts']+r['dur'])]
            overlaps.append(dict(layer=span['layer'],cpu_partition_us=end-start,
                                 gpu_kernel_overlap_us=interval_union(intersections),
                                 overlapping_kernel_count=len(intersections)))
    with gzip.open(path,'wt') as f: json.dump(data,f)
    return dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                gpu_kernel_count=len(kernels),overlap=overlaps,host_spans=spans.rows,
                scope='instrumented concurrency evidence, not clean wall costs; CPU span is elapsed not team CPU time')


@torch.inference_mode()
def measure(args,emit,model,name,n):
    dataset='holdout' if args.mode=='validate' else 'train'
    steps=16 if dataset=='train' else 32
    shares=TRAIN_SHARES if dataset=='train' else HOLD_SHARES
    if args.mode=='smoke': steps=2; shares=(0.,.375,1.)
    if args.mode=='refine': shares=(0.,.1,.2,.3,.4)
    measured_variants=variants(shares)
    reference_variants=measured_variants
    if args.mode=='refine':
        measured_variants=[(1.,0.,'serial')]+[(1.,s,'concurrent') for s in shares if s>0]
        reference_variants=[(1.,s,e) for s in shares for e in ('serial','concurrent')]
    path=args.artifacts/(name+'-prefix.pt')
    snapshot=torch.load(path,weights_only=True)
    assert snapshot['hashes']==tree_hashes({k:v for k,v in snapshot.items() if k!='hashes'})
    emit('prefix_verified',workload=name,n=n,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
         hashes=snapshot['hashes'],steps=steps,dataset=dataset,
         measured_variants=[key(v) for v in measured_variants],reference_variants=[key(v) for v in reference_variants])
    ids=snapshot['ids'].cuda(); assert ids.shape[1]>=n+steps
    selector=CapacityMicroBoundSelector(n+steps,fraction=.1)
    adapter=KimiCapacityOffload(model,n+steps,query_tile=256,key_tile=4096,
                              decode_backend='split',decode_key_tile=4096,selector=selector,
                              split_worker_cpus=(6,7,8,9))
    def forward(step,cache):
        return model(ids[:,n+step:n+step+1],past_key_values=cache,use_cache=True,logits_to_keep=1,
                     position_ids=torch.tensor([[n+step]],device='cuda'),
                     attention_mask={'full_attention':None,'linear_attention':None}).logits
    outputs={}; repeat_checks=[]; rng=random.Random(args.seed+n)
    try:
        for rep in range(-1,args.repeats):
            order=list(measured_variants); rng.shuffle(order)
            emit('order',workload=name,repeat=rep,variants=[key(v) for v in order])
            for fraction,share,execution in order:
                cache=restore_prefix(snapshot,model,adapter,selector)
                selector.fraction=fraction; adapter.split_cpu_share=share; adapter.split_execution=execution
                timings=[]; logits=[]
                for step in range(steps):
                    result=[]; timings.append(sample(lambda:result.append(forward(step,cache))))
                    logits.append(result[0].detach())
                assert adapter.length==n+steps
                value=torch.cat(logits,1).cpu(); assert torch.isfinite(value).all()
                variant=key((fraction,share,execution))
                if variant in outputs:
                    cmp=compare(outputs[variant],value)
                    repeat_checks.append(dict(variant=variant,repeat=rep,**cmp))
                    assert cmp['bit_equal'], ('repeat_drift',name,variant,cmp)
                else: outputs[variant]=value
                if rep>=0:
                    emit('trajectory',workload=name,n=n,dataset=dataset,variant=variant,repeat=rep,
                         samples=timings,total_ms=sum(t['ms'] for t in timings),
                         logits_sha256=tensor_hash(value),top1=value.argmax(-1).tolist())
            emit('runtime_check',workload=name,repeat=rep,affinity=check_affinity(),
                 allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
        # Refinement only times the problematic concurrent branch. Same-share
        # serial reference trajectories are still checked and saved separately.
        for fraction,share,execution in reference_variants:
            variant=key((fraction,share,execution))
            if variant in outputs:continue
            cache=restore_prefix(snapshot,model,adapter,selector)
            selector.fraction=fraction;adapter.split_cpu_share=share;adapter.split_execution=execution
            outputs[variant]=torch.cat([forward(step,cache) for step in range(steps)],1).cpu()
            emit('untimed_reference',workload=name,variant=variant,logits_sha256=tensor_hash(outputs[variant]))
        numerical=[]
        for fraction in sorted({v[0] for v in reference_variants}):
            for share in shares:
                a=outputs[key((fraction,share,'serial'))]; b=outputs[key((fraction,share,'concurrent'))]
                cmp=compare(a,b); numerical.append(dict(fraction=fraction,share=share,**cmp))
                assert cmp['bit_equal'], ('serial_concurrent_drift',name,fraction,share,cmp)
        torch.save(outputs,args.output.parent/(name+'-logits.pt'))
        emit('numerics',workload=name,serial_concurrent=numerical,repeats=repeat_checks)
        import kvoffload.kimi_split as split
        original=split.split_decode
        for fraction,share,execution in reference_variants:
            cache=restore_prefix(snapshot,model,adapter,selector)
            selector.fraction=fraction; adapter.split_cpu_share=share; adapter.split_execution=execution
            rows=[]; routes=[]; handles=[]; step=0
            for idx,layer in enumerate(model.model.layers):
                if hasattr(layer.mlp,'gate'):
                    def hook(module,inputs,output,idx=idx):
                        routes.append(dict(step=step,layer=idx,experts=output[2].detach().cpu().tolist()))
                    handles.append(layer.mlp.gate.register_forward_hook(hook))
            def captured(module,query,storage,key_tile=4096,cpu_share=0.,selector=None,stats=None,**kwargs):
                blocks=selector.select_blocks(module,query,storage)
                positions=select_token_positions(storage.length,blocks,selector.block_size)
                result=original(module,query,storage,key_tile,cpu_share,stats=stats,
                                selected_positions=positions,**kwargs)
                rows.append(dict(step=step,layer=module.layer_idx,blocks=list(blocks),
                                 geometry=geometry(positions,share),query_sha256=tensor_hash(query),
                                 output_sha256=tensor_hash(result)))
                return result
            split.split_decode=captured
            try:
                diag=[]
                for step in range(steps): diag.append(forward(step,cache))
                diag=torch.cat(diag,1).cpu()
            finally:
                split.split_decode=original
                for h in handles:h.remove()
            variant=key((fraction,share,execution)); cmp=compare(outputs[variant],diag)
            assert cmp['bit_equal'], ('diagnostic_drift',name,variant,cmp)
            emit('diagnostic',workload=name,n=n,dataset=dataset,variant=variant,
                 selections=rows,routes=routes,comparison=cmp,logits_sha256=tensor_hash(diag))
        # Complete-model traces with resident weights, not standalone replay.
        for fraction in ((.1,1.) if args.profile_after_workload and args.mode!='refine' else ()):
            for execution in ('serial','concurrent'):
                cache=restore_prefix(snapshot,model,adapter,selector)
                selector.fraction=fraction; adapter.split_cpu_share=.5; adapter.split_execution=execution
                trace=args.output.parent/f'trace-{name}-{fraction}-{execution}.json.gz'
                emit('resident_trace',workload=name,fraction=fraction,share=.5,execution=execution,
                     **save_trace(lambda:forward(0,cache),adapter,trace))
        emit('workload_complete',workload=name)
    finally: adapter.close()
    del outputs,snapshot,cache; torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['smoke','calibrate','calibrate_clean','refine','validate'],required=True)
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--predictor',type=Path);p.add_argument('--repeats',type=int,default=6)
    p.add_argument('--seed',type=int,default=41104)
    p.add_argument('--profile-after-workload',action='store_true',
                   help='diagnostic-only reproduction: never enable for accepted clean timings')
    args=p.parse_args(); args.output.parent.mkdir(parents=True,exist_ok=True)
    assert args.repeats>=6 or args.mode=='smoke'
    for tid in affinity_snapshot():os.sched_setaffinity(int(tid),{0,1,2,3})
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    assert os.environ.get('OMP_WAIT_POLICY')=='PASSIVE'
    seal=hashlib.sha256(args.predictor.read_bytes()).hexdigest() if args.predictor else None
    if args.mode=='validate':assert seal
    with args.output.open('x') as f:
        def emit(event,**fields):
            f.write(json.dumps(dict(event=event,time=time.time(),**fields))+'\n');f.flush()
        emit('started',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
             predictor_sha256=seal,parallel_info=torch.__config__.parallel_info(),
             affinity=affinity_snapshot(),wait_policy=os.environ.get('OMP_WAIT_POLICY'),
             torch_version=torch.__version__,cuda=torch.version.cuda)
        try:
            model=load_model(args.model_dir,emit)
            for name,n in (TRAIN[:1] if args.mode=='smoke' else TRAIN if args.mode in ('calibrate','calibrate_clean','refine') else HOLD):
                measure(args,emit,model,name,n)
            if args.mode=='calibrate':
                for name,n in HOLD:capture_hold(args,emit,model,name,n)
            if seal:assert seal==hashlib.sha256(args.predictor.read_bytes()).hexdigest()
            emit('complete')
        except Exception as ex:
            emit('failed',error=repr(ex));raise


if __name__=='__main__':main()
