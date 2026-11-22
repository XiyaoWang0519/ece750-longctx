"""Clean resident-model measurements for explicitly frozen configuration lists.

One process per thread team. Configuration JSON is recorded and hashed; no
profiler is imported or invoked. Numeric prefetch controls are mandatory.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_profile import load_model,sample,affinity_snapshot
from bench.kimi_sim_frozen import restore_prefix,tree_hashes,tensor_hash,compare
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from kvoffload.kimi_prefetch import FullHistoryPrefetch
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector
from kvoffload.kimi_cpu_attention import select_token_positions
from kvoffload.kimi_split import resolve_balance


def validate_config(c,threads):
    required={'name','backend','fraction','share','execution','prefetch','key_tile'}
    optional={'cpu_key_tile','schedule'}
    if not required.issubset(c) or not set(c).issubset(required|optional):raise ValueError('unexpected configuration fields')
    schedule=c.get('schedule','fixed')
    if schedule not in ('fixed','two_ended'):raise ValueError('schedule')
    if schedule=='two_ended' and (c['backend']!='split' or c['share']!=0 or c['execution']!='concurrent' or c['prefetch']):
        raise ValueError('two-ended schedule requires concurrent split, share 0 and no prefetch')
    if c['backend'] not in ('expanded','absorbed','selected','split'):raise ValueError('backend')
    if c['fraction'] not in (.1,1.) or not 0<=c['share']<=1:raise ValueError('fraction/share')
    if c['execution'] not in ('serial','concurrent') or c['key_tile']<1:raise ValueError('execution/tile')
    if c.get('cpu_key_tile') is not None and (isinstance(c['cpu_key_tile'],bool) or c['cpu_key_tile']<1):
        raise ValueError('cpu_key_tile')
    if c['execution']=='concurrent' and threads>6:raise ValueError('overlapping physical CPU teams')
    if c['backend']!='split' and (c['share'] or c['execution']!='serial' or c['prefetch'] or c.get('cpu_key_tile') is not None):
        raise ValueError('non-split configuration')
    if c['backend'] in ('expanded','absorbed') and c['fraction']!=1.:raise ValueError('absorbed full-history only')
    if c['prefetch'] and c['fraction']!=1.:raise ValueError('no query-oracle prefetch')


@torch.inference_mode()
def measure(a,emit,model,path,configs):
    parent_emit=emit
    def emit(event,**fields):parent_emit(event,workload=path.stem,**fields)
    snapshot=torch.load(path,weights_only=True)
    assert tree_hashes({k:v for k,v in snapshot.items() if k!='hashes'})==snapshot['hashes']
    n=snapshot['n'];assert n+a.steps<=1048576 and snapshot['ids'].shape[1]>=n+a.steps
    # Capture may reserve a larger index. Trim only unused future bounds so
    # shorter contexts do not carry a 1M GPU index into their measurements.
    rows=math.ceil((n+a.steps)/16)
    for state in snapshot['selector'].values():
        for key in ('lo','hi'):state[key]=state[key][:rows].clone()
    selector_class=CompactCapacityMicroBoundSelector if a.index_format=='bf16_exact' else CapacityMicroBoundSelector
    selector=selector_class(n+a.steps,fraction=.1)
    adapter=KimiCapacityOffload(model,n+a.steps,query_tile=256,key_tile=4096,
        decode_backend='split',decode_key_tile=4096,selector=selector,
        split_worker_cpus=tuple(range(6,6+a.threads)))
    ids=snapshot['ids'].cuda();outputs={};prefetch=None
    emit('workload',path=str(path),n=n,source_tensor_hashes=snapshot['hashes'],trimmed_index_rows=rows)
    def trajectory(c):
        nonlocal prefetch
        cache=restore_prefix(snapshot,model,adapter,selector)
        selector.fraction=c['fraction'];adapter.decode_backend=c['backend']
        adapter.split_cpu_share=c['share'];adapter.split_execution=c['execution']
        adapter.decode_key_tile=c['key_tile'];adapter.split_cpu_key_tile=c.get('cpu_key_tile')
        adapter.split_schedule=c.get('schedule','fixed')
        torch.cuda.reset_peak_memory_stats()
        if c['prefetch']:prefetch=FullHistoryPrefetch(adapter)
        timings=[];logits=[]
        try:
            for step in range(a.steps):
                value=[]
                def forward():
                    value.append(model(ids[:,n+step:n+step+1],past_key_values=cache,use_cache=True,
                        position_ids=torch.tensor([[n+step]],device='cuda'),logits_to_keep=1,
                        attention_mask={'full_attention':None,'linear_attention':None}).logits)
                timings.append(sample(forward));logits.append(value[0].detach())
            metrics=[dict(x.stats) for x in prefetch.caches.values()] if prefetch else []
            if c['backend']=='split':
                payload=sum(row['kv_h2d_bytes'] for row in adapter.split_stats)
            elif c['backend']=='selected':
                payload=selector.metrics['kv_h2d_bytes']
            elif c['backend']=='absorbed':
                token_bytes=sum((store.latent.shape[-1]+store.shared.shape[-1])*store.latent.element_size()
                                for store in adapter.stores.values())
                payload=token_bytes*sum(range(n+1,n+a.steps+1))
            else:
                payload=None
            balance=[{k:row[k] for k in ('layer','cpu_tokens','gpu_tokens','balance_share','cpu_partition_ms',
                                         'gpu_partition_ms','balance_gap_ms')}
                     for row in map(resolve_balance,adapter.split_stats)] if c.get('schedule')=='two_ended' else None
            return torch.cat(logits,1).cpu(),timings,metrics,payload,balance
        finally:
            if prefetch is not None:prefetch.close();prefetch=None
    try:
        rng=random.Random(a.seed+n)
        for rep in range(-1,a.repeats):
            order=list(configs);rng.shuffle(order)
            for c in order:
                emit('case_started',n=n,config=c,repeat=rep,index_format=a.index_format)
                value,timings,metrics,payload,balance=trajectory(c)
                assert torch.isfinite(value).all()
                # A run-time split changes BF16/FP32 rounding between repeats.
                if c['name'] not in outputs:outputs[c['name']]=value
                elif c.get('schedule')!='two_ended':assert torch.equal(outputs[c['name']],value),('repeat drift',c)
                if rep>=0:emit('trajectory',n=n,config=c,repeat=rep,samples=timings,
                    total_ms=sum(s['ms'] for s in timings),logits_sha256=tensor_hash(value),prefetch=metrics,
                    logical_kv_h2d_bytes=payload,balance=balance,
                    allocated=torch.cuda.memory_allocated(),peak_allocated=torch.cuda.max_memory_allocated())
            masks=affinity_snapshot();allowed={tuple(range(a.threads)),tuple(range(6,6+a.threads))}
            assert all(tuple(v) in allowed for v in masks.values()),masks
            emit('runtime_check',n=n,repeat=rep,affinity=masks)
        # Untimed matched arithmetic reference; never compare different kernels
        # as though BF16 reordering must be bit-identical.
        for c in configs:
            if c.get('schedule')=='two_ended':
                ref=dict(name='two-ended-reference',backend='absorbed' if c['fraction']==1. else 'selected',
                         fraction=c['fraction'],share=0.,execution='serial',prefetch=False,key_tile=c['key_tile'])
                actual,_,_,_,_=trajectory(ref);candidate=outputs[c['name']]
                emit('numeric_reference',n=n,config=c,comparison=compare(actual,candidate),
                     argmax_matches=(actual.argmax(-1)==candidate.argmax(-1)).sum().item(),steps=a.steps)
            elif c['prefetch'] or c['execution']=='concurrent':
                ref=dict(c,prefetch=False,execution='serial')
                actual,_,_,_,_=trajectory(ref);result=compare(actual,outputs[c['name']])
                emit('numeric_reference',n=n,config=c,comparison=result)
                assert result['bit_equal'],c
        # Baseline-only geometry is the simulator input, never candidate timing
        # or candidate-specific selections. Keep diagnostics outside clean runs.
        import kvoffload.kimi_split as split
        original=split.split_decode
        for fraction in (.1,1.):
            selections=[]
            def captured(module,query,storage,key_tile=4096,cpu_share=0.,selector=None,stats=None,**kwargs):
                blocks=selector.select_blocks(module,query,storage)
                positions=select_token_positions(storage.length,blocks,selector.block_size)
                result=original(module,query,storage,key_tile,cpu_share,stats=stats,
                                selected_positions=positions,**kwargs)
                selections.append(dict(step=storage.length-n-1,layer=module.layer_idx,blocks=list(blocks),
                                       query_sha256=tensor_hash(query),output_sha256=tensor_hash(result)))
                return result
            baseline=dict(name=f'baseline-{fraction}',backend='split',fraction=fraction,share=0.,
                          execution='serial',prefetch=False,key_tile=4096)
            split.split_decode=captured
            try:value,_,_,_,_=trajectory(baseline)
            finally:split.split_decode=original
            matches=[c for c in configs if all(c[k]==baseline[k] for k in baseline if k!='name')]
            for c in matches:assert torch.equal(outputs[c['name']],value),('diagnostic drift',c)
            emit('baseline_trace',n=n,fraction=fraction,selections=selections,logits_sha256=tensor_hash(value))
        torch.save(outputs,a.output.parent/f'{path.stem}-t{a.threads}-logits.pt')
        emit('workload_complete',n=n)
    finally:
        if prefetch is not None:prefetch.close()
        adapter.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--prefix',type=Path,nargs='+',required=True)
    p.add_argument('--configs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',choices=['train','holdout'],required=True)
    p.add_argument('--predictor',type=Path)
    p.add_argument('--index-format',choices=['fp32','bf16_exact'],default='bf16_exact')
    p.add_argument('--threads',type=int,choices=[1,2,4,6,8,12],required=True)
    p.add_argument('--steps',type=int,default=16);p.add_argument('--repeats',type=int,default=6)
    p.add_argument('--seed',type=int,default=44104);a=p.parse_args()
    configs=json.loads(a.configs.read_text());assert configs and len({c['name'] for c in configs})==len(configs)
    for c in configs:validate_config(c,a.threads)
    seal=hashlib.sha256(a.predictor.read_bytes()).hexdigest() if a.predictor else None
    if a.dataset=='holdout' and seal is None:raise ValueError('holdout requires a frozen predictor')
    assert a.steps>=1 and a.repeats>=6 and os.environ.get('OMP_WAIT_POLICY')=='PASSIVE'
    for tid in affinity_snapshot():os.sched_setaffinity(int(tid),set(range(a.threads)))
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    with a.output.open('x') as f:
        def emit(event,**fields):
            f.write(json.dumps(dict(event=event,time=time.time(),**fields))+'\n');f.flush()
        emit('started',args={k:[str(p) for p in v] if isinstance(v,list) else str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
             predictor_sha256=seal,
             configs_sha256=hashlib.sha256(a.configs.read_bytes()).hexdigest(),torch_version=torch.__version__,
             cuda=torch.version.cuda,parallel_info=torch.__config__.parallel_info())
        try:
            model=load_model(a.model_dir,emit)
            for path in a.prefix:measure(a,emit,model,path,configs)
            if seal:assert hashlib.sha256(a.predictor.read_bytes()).hexdigest()==seal
            emit('complete')
        except Exception as error:emit('failed',error=repr(error));raise


if __name__=='__main__':main()
