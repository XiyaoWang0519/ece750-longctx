"""Bounded profiling corpus for a host-specific simulator; no simulator fitting.

Latency samples are uninstrumented. Timeline/CUDA event/profiler runs are separate.
Existing attention implementations are imported unchanged. All CUDA via gpu-submit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_split_profile import selected_positions, environment
from kvoffload.kimi_cpu_attention import absorbed_partial, merge_partials
from kvoffload.kimi_split import split_decode

ROOT = Path(__file__).resolve().parents[1]
SHARES = (0., .1, .25, .5, 1.)


def affinity_snapshot():
    result={}
    for t in Path('/proc/self/task').iterdir():
        try:result[t.name]=sorted(os.sched_getaffinity(int(t.name)))
        except ProcessLookupError:pass
    return result


def percentile(xs, p):
    xs = sorted(xs)
    i = (len(xs)-1)*p
    return xs[int(i)] + (xs[math.ceil(i)]-xs[int(i)])*(i-int(i))


def stats(xs):
    return dict(n=len(xs), p50_ms=percentile(xs,.5), p95_ms=percentile(xs,.95),
                min_ms=min(xs), max_ms=max(xs))


def geometry(n, block, fraction, seed):
    pos = selected_positions(n, block, fraction, seed)
    lengths = []
    for i, value in enumerate(pos.tolist()):
        if i == 0 or value != int(pos[i-1])+1: lengths.append(1)
        else: lengths[-1] += 1
    return pos, dict(selected_tokens=len(pos), run_count=len(lengths), run_lengths=lengths,
                     selection_sha256=hashlib.sha256(pos.numpy().tobytes()).hexdigest())


def cases(suite):
    # Sparse factorial: broad lengths/layout, then controlled one-factor probes.
    result=[]
    for n in (4096,16384,65536,131072):
        for block in (128,4096):
            for fraction in (.1,1.):
                result.append((n,block,fraction,4,'hot','shared'))
    for threads in (1,12):
        for fraction in (.1,1.):
            result.append((16384,128,fraction,threads,'hot','shared'))
    for n in (16384,131072):
        for fraction in (.1,1.):
            result.append((n,128,fraction,4,'evict','shared'))
    for threads in (1,4):
        result.append((16384,4096,.1,threads,'hot','separate'))
    if suite == 'resident':
        result=[x for x in result if x[0] in (16384,131072) and x[3:]==(4,'hot','shared')]
    if suite == 'holdout':
        result=[(n,b,f,t,c,a) for n,b,f,t,c,a in
                [(8192,128,.1,4,'hot','shared'),(32768,4096,.1,4,'hot','shared'),
                 (98304,128,1.,4,'hot','shared'),(32768,128,.25,2,'hot','shared'),
                 (65536,4096,.25,4,'evict','shared')]]
    return [dict(history=n,block=bl,fraction=f,threads=t,cache=c,affinity=a)
            for n,bl,f,t,c,a in dict.fromkeys(result)]


class Timeline:
    def __init__(self):
        self.origin=time.perf_counter_ns(); self.rows=[]; self.events=[]
    @contextmanager
    def stage(self,name,cuda=False):
        a=b=None
        if cuda:
            a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True); a.record()
        start=time.perf_counter_ns()
        with torch.profiler.record_function('sim/'+name): yield
        end=time.perf_counter_ns()
        if cuda: b.record(); self.events.append((name,a,b))
        self.rows.append(dict(stage=name,thread=threading.get_native_id(),
                             start_ms=(start-self.origin)/1e6,end_ms=(end-self.origin)/1e6))
    def finish(self):
        torch.cuda.synchronize()
        return dict(host_spans=self.rows,cuda_stream_windows_ms=[dict(stage=n,ms=a.elapsed_time(b)) for n,a,b in self.events],
                    scope='instrumented host spans and stream windows; NOT device busy times; not additive to wall')


class Packed:
    def __init__(self,c,s,pos,threads,affinity,seed,worker_cpus=None):
        torch.manual_seed(seed)
        self.c,self.s,self.pos=c,s,pos
        self.ql=torch.randn(32,1,512,device='cuda'); self.qs=torch.randn(32,1,64,device='cuda')
        self.qp=torch.tensor([len(c)-1]); self.qpg=self.qp.cuda()
        self.hql=torch.empty_like(self.ql,device='cpu',pin_memory=True)
        self.hqs=torch.empty_like(self.qs,device='cpu',pin_memory=True)
        self.hout=torch.empty(32,1,512,pin_memory=True); self.hlse=torch.empty(32,1,pin_memory=True)
        self.dout=self.hout.cuda(); self.dlse=self.hlse.cuda()
        self.buffers={}
        for share in SHARES:
            cut=math.floor(len(pos)*share); cp,gp=pos[:cut],pos[cut:]
            cc=torch.empty(cut,512,dtype=torch.bfloat16); cs=torch.empty(cut,64,dtype=torch.bfloat16)
            hc=torch.empty(len(gp),512,dtype=torch.bfloat16,pin_memory=True)
            hs=torch.empty(len(gp),64,dtype=torch.bfloat16,pin_memory=True)
            hp=gp.pin_memory()
            self.buffers[share]=(cp,gp,cc,cs,hc,hs,hp,hc.cuda(),hs.cuda(),hp.cuda())
        def init():
            if worker_cpus is not None: os.sched_setaffinity(0,set(worker_cpus))
            torch.set_num_threads(threads)
            if affinity=='separate': os.sched_setaffinity(0,set(range(4,12)))
        self.pool=ThreadPoolExecutor(max_workers=1,initializer=init)
        self.worker=self.pool.submit(lambda:dict(tid=threading.get_native_id(),threads=torch.get_num_threads(),
                                                  affinity=sorted(os.sched_getaffinity(0)))).result()
    def close(self): self.pool.shutdown()
    def partial(self,q1,q2,c,s,p,qp):
        return absorbed_partial(q1,q2,c,s,p,qp,192**-.5,4096)
    @torch.inference_mode()
    def run(self,share,parallel=False,timeline=None):
        from contextlib import nullcontext
        def stage(n,cuda=False): return timeline.stage(n,cuda) if timeline else nullcontext()
        cp,gp,cc,cs,hc,hs,hp,dc,ds,dp=self.buffers[share]
        if len(cp):
            with stage('query_d2h_and_ready',True):
                self.hql.copy_(self.ql,non_blocking=True); self.hqs.copy_(self.qs,non_blocking=True)
                torch.cuda.synchronize()
        @torch.inference_mode()
        def cpu():
            with stage('cpu_gather'):
                torch.index_select(self.c,0,cp,out=cc);torch.index_select(self.s,0,cp,out=cs)
            with stage('cpu_attention'):
                return self.partial(self.hql,self.hqs,cc,cs,cp,self.qp)
        future=self.pool.submit(cpu) if len(cp) and parallel else None
        cr=cpu() if len(cp) and not parallel else None
        gr=None
        if len(gp):
            with stage('gpu_branch_host_gather'):
                torch.index_select(self.c,0,gp,out=hc);torch.index_select(self.s,0,gp,out=hs)
            with stage('kv_position_h2d',True):
                dc.copy_(hc,non_blocking=True);ds.copy_(hs,non_blocking=True);dp.copy_(hp,non_blocking=True)
            with stage('gpu_attention_including_validation',True):
                gr=self.partial(self.ql,self.qs,dc,ds,dp,self.qpg)
        if future:
            with stage('wait_cpu'): cr=future.result()
        if cr is not None:
            with stage('partial_staging_h2d',True):
                self.hout.copy_(cr[0]);self.hlse.copy_(cr[1])
                self.dout.copy_(self.hout,non_blocking=True);self.dlse.copy_(self.hlse,non_blocking=True)
                cr=(self.dout,self.dlse)
        with stage('merge',True):
            if cr is None:return gr
            if gr is None:return cr
            return merge_partials(*cr,*gr)


def trace_call(operation,path):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function('sim/trace_window'):
            operation();torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    with gzip.open(path,'rt') as f: data=json.load(f)['traceEvents']
    cats={}
    for row in data:
        if row.get('ph')=='X':
            key=row.get('cat',''); info=cats.setdefault(key,dict(count=0,sum_duration_us=0))
            info['count']+=1;info['sum_duration_us']+=row.get('dur',0)
    return dict(path=path.name,categories=cats,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope='instrumented diagnostic only; overlapping durations must not be added')


def sample(operation):
    torch.cuda.synchronize(); before=resource.getrusage(resource.RUSAGE_SELF); start=time.perf_counter_ns()
    operation(); torch.cuda.synchronize()
    elapsed=(time.perf_counter_ns()-start)/1e6; after=resource.getrusage(resource.RUSAGE_SELF)
    return dict(ms=elapsed,voluntary_switches=after.ru_nvcsw-before.ru_nvcsw,
                involuntary_switches=after.ru_nivcsw-before.ru_nivcsw,
                minor_faults=after.ru_minflt-before.ru_minflt)


def measure_variants(variants,repeats,warmup,rng,prepare=None):
    # Each round contains every variant exactly once, in shuffled order.
    for _ in range(warmup):
        for op in variants.values():
            if prepare:prepare()
            op();torch.cuda.synchronize()
    samples={name:[] for name in variants};order=[]
    for rep in range(repeats):
        names=list(variants);rng.shuffle(names);order.append(names)
        for name in names:
            if prepare:prepare()
            samples[name].append(dict(round=rep,**sample(variants[name])))
    return samples,order


@torch.inference_mode()
def sweep(args,emit,model=None):
    rng=random.Random(args.order_seed)
    eviction_cpu=torch.zeros(256*1024**2//4)
    eviction_gpu=torch.zeros(256*1024**2//4,device='cuda')
    def evict():
        eviction_cpu.add_(1);eviction_gpu.add_(1);torch.cuda.synchronize()
    configs=cases(args.suite);rng.shuffle(configs)
    for index,cfg in enumerate(configs):
        os.sched_setaffinity(0,set(range(12)));torch.set_num_threads(cfg['threads'])
        torch.manual_seed(args.seed+cfg['history'])
        c=torch.randn(cfg['history'],512).bfloat16().pin_memory()
        s=torch.randn(cfg['history'],64).bfloat16().pin_memory()
        pos,geom=geometry(cfg['history'],cfg['block'],cfg['fraction'],args.seed)
        packed=Packed(c,s,pos,cfg['threads'],cfg['affinity'],args.seed)
        if cfg['affinity']=='separate':os.sched_setaffinity(0,set(range(4)))
        module=SimpleNamespace(num_heads=32,kv_lora_rank=512,qk_nope_head_dim=128,qk_rope_head_dim=64,
                               v_head_dim=128,layer_idx=0,scaling=192**-.5,
                               kv_b_proj=SimpleNamespace(weight=torch.randn(32*256,512,device='cuda').bfloat16()*.04))
        q=torch.randn(1,32,1,192,device='cuda').bfloat16()*.2
        store=SimpleNamespace(latent=c,shared=s,length=len(c))
        variants={}
        for share in SHARES:
            variants[f'packed_serial/{share}']=lambda share=share:packed.run(share)
            variants[f'packed_concurrent/{share}']=lambda share=share:packed.run(share,True)
            variants[f'adapter/{share}']=lambda share=share:split_decode(module,q,store,4096,share,selected_positions=pos)
        ref=packed.run(0.)
        for share in SHARES:
            for concurrent in (False,True):
                actual=packed.run(share,concurrent)
                torch.testing.assert_close(actual[0],ref[0],atol=5e-5,rtol=5e-4)
                torch.testing.assert_close(actual[1],ref[1],atol=5e-5,rtol=5e-5)
        ref=variants['adapter/0.0']()
        for share in SHARES:torch.testing.assert_close(variants[f'adapter/{share}'](),ref,atol=.002,rtol=.01)
        # Isolated stage costs, not inferred from sums of concurrent paths.
        pc=c.index_select(0,pos);ps=s.index_select(0,pos)
        hc=pc.pin_memory();hs=ps.pin_memory();dc=hc.cuda();ds=hs.cuda();dp=pos.cuda()
        ql=packed.ql.cpu();qs=packed.qs.cpu()
        component_ops={
            'cpu_gather':lambda:(c.index_select(0,pos),s.index_select(0,pos)),
            'cpu_convert':lambda:(pc.float(),ps.float()),
            'cpu_attention':lambda:packed.partial(ql,qs,pc,ps,pos,packed.qp),
            'gpu_attention':lambda:packed.partial(packed.ql,packed.qs,dc,ds,dp,packed.qpg),
            'h2d':lambda:(dc.copy_(hc,non_blocking=True),ds.copy_(hs,non_blocking=True)),
            'd2h':lambda:(hc.copy_(dc,non_blocking=True),hs.copy_(ds,non_blocking=True)),
            'query_d2h':lambda:(packed.hql.copy_(packed.ql,non_blocking=True),packed.hqs.copy_(packed.qs,non_blocking=True)),
            'partial_h2d':lambda:(packed.dout.copy_(packed.hout,non_blocking=True),packed.dlse.copy_(packed.hlse,non_blocking=True)),
            'launch':lambda:dc[:1].add_(0), 'sync':lambda:None}
        comp,comporder=measure_variants(component_ops,args.repeats,args.warmup,rng,evict if cfg['cache']=='evict' else None)
        emit('components',config=cfg,geometry=geom,samples=comp,order=comporder,
             summaries={name:stats([x['ms'] for x in vals]) for name,vals in comp.items()},
             scope='isolated components with completion sync; gather/convert allocate; transfer buffers preallocated',
             kv_payload_bytes=len(pos)*576*2,query_payload_bytes=73728,partial_payload_bytes=65664)
        del component_ops,pc,ps,hc,hs,dc,ds,dp,ql,qs
        data,order=measure_variants(variants,args.repeats,args.warmup,rng,evict if cfg['cache']=='evict' else None)
        emit('case',index=index,config=cfg,geometry=geom,worker=packed.worker,
             main_affinity=sorted(os.sched_getaffinity(0)),thread_affinities=affinity_snapshot(),loadavg=os.getloadavg(),samples=data,order=order,
             summaries={name:stats([x['ms'] for x in vals]) for name,vals in data.items()},
             memory_allocated=torch.cuda.memory_allocated(),memory_reserved=torch.cuda.memory_reserved(),
             cache_scope='hot reuse' if cfg['cache']=='hot' else '256MiB CPU +256MiB GPU eviction attempt outside timing; cold state not guaranteed',
             correctness='same-input partial and adapter comparisons passed')
        # Diagnostics are separate from clean latency and fixed before seeing timings.
        if cfg['history'] in (16384,131072) and cfg['threads']==4 and cfg['cache']=='hot':
            for concurrent in (False,True):
                tl=Timeline();packed.run(.5,concurrent,tl)
                emit('timeline',config=cfg,share=.5,concurrent=concurrent,**tl.finish())
            if cfg['history']==16384 and cfg['fraction']==.1 and cfg['block']==4096:
                trace=args.output.parent/f'trace-{args.output.stem}-{cfg["affinity"]}.json.gz'
                emit('trace',config=cfg,**trace_call(lambda:packed.run(.5,True),trace))
        packed.close();del packed,variants,store,module,q,c,s,ref
        torch.cuda.empty_cache()
        if time.monotonic()-args.started>args.max_seconds:raise TimeoutError('Bounded profile time exceeded')


def load_model(path,emit):
    from transformers import KimiLinearForCausalLM
    from bench.kimi_capacity_probe import MODEL_ID,REVISION,kernel_preflight
    from kvoffload.kimi_capacity import install_fla_kda
    manifest=json.loads((path/'capacity_snapshot.json').read_text())
    assert manifest['repo_id']==MODEL_ID and manifest['revision']==REVISION
    for name,digest in manifest['metadata_sha256'].items():assert hashlib.sha256((path/name).read_bytes()).hexdigest()==digest
    emit('kernel_preflight',**kernel_preflight());install_fla_kda()
    KimiLinearForCausalLM._keep_in_fp32_modules_strict=['A_log','dt_bias']
    model,info=KimiLinearForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map={'':'cpu'},attn_implementation='sdpa',output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    model=model.eval().cuda()
    assert all(p.is_cuda for p in model.parameters())
    emit('model_loaded',revision=REVISION,allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
    return model


@torch.inference_mode()
def model_profile(args,emit,model):
    from transformers import AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from kvoffload.kimi_capacity import KimiCapacityOffload
    from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
    tokenizer=AutoTokenizer.from_pretrained(args.model_dir,trust_remote_code=True)
    base=tokenizer.encode('The laboratory access code is 5918274. Record each observation and check the final measurement. ',add_special_tokens=False)
    n=8192;tokens=(base*(n//len(base)+2))[:n+1];ids=torch.tensor(tokens,device='cuda')[None]
    selector=CapacityMicroBoundSelector(n+1,fraction=.1)
    adapter=KimiCapacityOffload(model,n+1,query_tile=256,key_tile=4096,decode_backend='split',decode_key_tile=4096,selector=selector)
    def forward(a,b,cache):
        return model(ids[:,a:b],past_key_values=cache,use_cache=True,logits_to_keep=1,
                     position_ids=torch.arange(a,b,device='cuda')[None],
                     attention_mask={'full_attention':None,'linear_attention':None}).logits
    cache=DynamicCache(config=model.config)
    begin=time.perf_counter()
    for a in range(0,n,512):forward(a,a+512,cache)
    torch.cuda.synchronize();prefill=time.perf_counter()-begin
    saved=copy.deepcopy(cache);selector.promote('cuda');torch.cuda.synchronize()
    emit('model_input',tokens=tokens,input_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),prefill_seconds=prefill,
         timing_scope='decode wall includes selection/currentappend/all layers; reset excluded; teacher-forced fixed token, no quality evaluation')
    rng=random.Random(args.order_seed);variants=[(f,s) for f in (.1,1.) for s in SHARES]
    records={str(v):[] for v in variants};outputs={};dispatch={}
    for rep in range(-args.warmup,args.repeats):
        rng.shuffle(variants)
        for f,share in variants:
            selector.restore_device_index();selector.fraction=f
            for store in adapter.stores.values():store.length=n
            adapter.split_stats.clear();adapter.split_cpu_share=share
            cache=copy.deepcopy(saved)
            torch.cuda.synchronize()
            result=[]
            timing=sample(lambda:result.append(forward(n,n+1,cache)))
            assert torch.isfinite(result[0]).all() and adapter.length==n+1
            if rep>=0:records[str((f,share))].append(dict(round=rep,**timing))
            outputs[str((f,share))]=result[0].float().cpu();dispatch[str((f,share))]=list(adapter.split_stats)
    torch.save(outputs,args.output.parent/'model-logits.pt')
    for key,vals in records.items():
        emit('model_decode',variant=key,samples=vals,summary=stats([r['ms'] for r in vals]),dispatch=dispatch[key],
             top1=outputs[key].argmax(-1).tolist())
    # Diagnostic selection traces run AFTER all clean timing samples.
    for f,share in [(f,s) for f in (.1,1.) for s in SHARES]:
        selected=[]
        selector.trace_callback=lambda module,blocks,length:selected.append(dict(layer=module.layer_idx,blocks=list(blocks),history=length))
        selector.restore_device_index();selector.fraction=f
        for store in adapter.stores.values():store.length=n
        cache=copy.deepcopy(saved);adapter.split_cpu_share=share;adapter.split_stats.clear()
        forward(n,n+1,cache);torch.cuda.synchronize()
        emit('model_selection',variant=str((f,share)),block_size=selector.block_size,selections=selected,
             dispatch=list(adapter.split_stats),scope='diagnostic replay outside timing')
    selector.trace_callback=None
    # End-to-end trace categories of the actual reference integration.
    selector.restore_device_index();selector.fraction=.1
    for store in adapter.stores.values():store.length=n
    cache=copy.deepcopy(saved);adapter.split_cpu_share=.25
    from kvoffload.kimi_profiling import KimiActivityProfiler
    profiler=KimiActivityProfiler(model,torch.device('cuda'),args.output.parent,emit)
    adapter.diagnostics=profiler
    with profiler.capture('real-model',n,1):forward(n,n+1,cache)
    profiler.close();adapter.diagnostics=None
    adapter.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['base','holdout','resident'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=30);p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--seed',type=int,default=750);p.add_argument('--order-seed',type=int,default=1)
    p.add_argument('--max-seconds',type=int,default=1800);p.add_argument('--model-dir',type=Path)
    args=p.parse_args()
    if args.repeats<20 or args.warmup<3:raise ValueError('Require >=20 samples and >=3 warmups')
    if args.suite=='resident' and args.model_dir is None:raise ValueError('Resident suite requires actual checkpoint')
    if not torch.cuda.is_available():raise RuntimeError('CUDA allocation required')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    args.output.parent.mkdir(parents=True,exist_ok=True);args.started=time.monotonic()
    with args.output.open('x') as f:
        def emit(event,**fields):
            f.write(json.dumps(dict(event=event,time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**fields))+'\n');f.flush()
        emit('started',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},environment=environment('cuda'),
             parallel_info=torch.__config__.parallel_info(),shape=dict(heads=32,rank=512,shared=64,nope=128,value=128,dtype='bf16_storage_fp32_compute'),
             source_sha256={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [Path(__file__),ROOT/'kvoffload/kimi_cpu_attention.py',ROOT/'kvoffload/kimi_split.py']})
        try:
            model=load_model(args.model_dir,emit) if args.suite=='resident' else None
            sweep(args,emit,model)
            if model is not None:model_profile(args,emit,model)
            emit('complete',elapsed_seconds=time.monotonic()-args.started)
        except Exception as ex:
            emit('failed',error=repr(ex));raise

if __name__=='__main__':main()
