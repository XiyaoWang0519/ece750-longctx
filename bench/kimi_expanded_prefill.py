"""Paired clean full-model prefill continuations from immutable real states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_profile import load_model,sample,affinity_snapshot
from bench.kimi_sim_frozen import tree_hashes,tensor_hash,freeze_prefix
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector


def continuation(snapshot,stream,count):
    stream=stream.reshape(-1);saved=snapshot['ids'].reshape(-1);n=snapshot['n']
    if n==0:return stream[:count].tolist(),0
    # Legacy snapshots may begin at a character offset in the same corpus.
    # The first BPE token can differ at that cut; all remaining saved tokens
    # must match a contiguous slice before any continuation is accepted.
    needle=saved[1:65].numpy().tobytes();haystack=stream.numpy().tobytes()
    begin=0
    while True:
        found=haystack.find(needle,begin)
        if found<0:raise ValueError('snapshot does not match continuation token stream')
        offset=found//stream.element_size()-1
        if found%stream.element_size()==0 and offset>=0 and offset+n+count<=len(stream):
            candidate=stream[offset+1:offset+len(saved)]
            if torch.equal(candidate,saved[1:]):return stream[offset+n:offset+n+count].tolist(),offset
        begin=found+1


def restore_prefill(snapshot,model,adapter,selector,device):
    from transformers.cache_utils import DynamicCache
    from bench.kimi_sim_frozen import tree_copy
    from kvoffload.kimi_capacity import CpuLatents
    n=snapshot['n'];capacity=adapter.capacity
    if n==0:adapter.clear()
    selector.clear()
    rows=(capacity+selector.micro.block_size-1)//selector.micro.block_size
    selector.cpu_states={i:{k:v[:rows].clone() if isinstance(v,torch.Tensor) else v for k,v in state.items()}
                         for i,state in snapshot['selector'].items()}
    for state in selector.cpu_states.values():
        for k,fill in [('lo',torch.inf),('hi',-torch.inf)]:
            old=state[k]
            if old.shape[0]<rows:
                state[k]=torch.cat((old,torch.full((rows-old.shape[0],old.shape[1]),fill,dtype=old.dtype)))
    cache=DynamicCache(config=model.config)
    for layer,state in zip(cache.layers,snapshot['cache']):layer.__dict__.update(tree_copy(state,device))
    for idx,state in snapshot['stores'].items():
        if idx not in adapter.stores:
            adapter.stores[idx]=CpuLatents(capacity,state['latent'].shape[1],state['shared'].shape[1],state['latent'].dtype,torch.device(device).type=='cuda')
        store=adapter.stores[idx]
        store.latent[:n].copy_(state['latent']);store.shared[:n].copy_(state['shared']);store.length=n
    return cache


@torch.inference_mode()
def measure(a,emit,model,path):
    parent_emit=emit
    def emit(event,**fields):parent_emit(event,workload=path.stem,**fields)
    snapshot=torch.load(path,weights_only=True)
    assert tree_hashes({k:v for k,v in snapshot.items() if k!='hashes'})==snapshot['hashes']
    n=snapshot['n'];queries=[q for q in a.queries if n+q<=1048576]
    if not queries:raise ValueError('no legal continuation at this prefix')
    capacity=snapshot.get('reserved_capacity',n+max(queries))
    assert n+max(queries)<=capacity<=1048576
    stream=torch.load(a.tokens,weights_only=True)
    tokens,token_offset=continuation(snapshot,stream,max(queries))
    ids=torch.tensor(tokens,device='cuda')[None]
    # Build the CPU index during prefill exactly as the production adapter does.
    # Its later GPU upload is measured separately after all clean forwards.
    selector_class=CompactCapacityMicroBoundSelector if a.index_format=='bf16_exact' else CapacityMicroBoundSelector
    selector=selector_class(capacity,fraction=.1)
    adapter=KimiCapacityOffload(model,capacity,query_tile=256,key_tile=4096,
                               decode_backend='split',selector=selector)
    def restore():return restore_prefill(snapshot,model,adapter,selector,'cuda')
    outputs={};rng=random.Random(55104+n)
    emit('workload',n=n,capacity=capacity,path=str(path),source_hashes=snapshot['hashes'],continuation=tokens,token_stream_offset=token_offset,
         token_stream_sha256=hashlib.sha256(a.tokens.read_bytes()).hexdigest(),
         scope='prefill includes incremental CPU index building; GPU index upload, restore and loading are separate')
    try:
        for repeat in range(-1,a.repeats):
            order=[(q,b) for q in queries for b in ('reference','flash_tiled')];rng.shuffle(order)
            for q,backend in order:
                cache=restore();adapter.prefill_backend=backend;value=[]
                torch.cuda.reset_peak_memory_stats()
                timing=sample(lambda:value.append(model(ids[:,:q],past_key_values=cache,use_cache=True,
                    position_ids=torch.arange(n,n+q,device='cuda')[None],logits_to_keep=1,
                    attention_mask={'full_attention':None,'linear_attention':None}).logits))
                result=value[0].detach().cpu();assert torch.isfinite(result).all()
                key=f'{q}/{backend}'
                if key in outputs:assert torch.equal(result,outputs[key]),('repeat drift',key)
                else:outputs[key]=result
                if repeat>=0:emit('prefill_sample',n=n,capacity=capacity,query_tokens=q,backend=backend,repeat=repeat,
                    timing=timing,logits_sha256=tensor_hash(result),peak_allocated=torch.cuda.max_memory_allocated())
        torch.save(outputs,a.output.parent/f'{path.stem}-prefill-logits.pt')
        if n:
            for repeat in range(-1,a.repeats):
                cache=restore();source_bytes=selector.cpu_index_bytes
                payload=getattr(selector,'upload_bytes',source_bytes)
                torch.cuda.reset_peak_memory_stats()
                timing=sample(lambda:selector.promote('cuda'))
                if repeat>=0:emit('index_upload_sample',n=n,capacity=capacity,repeat=repeat,
                    payload_bytes=payload,source_bytes=source_bytes,index_format=a.index_format,timing=timing,peak_allocated=torch.cuda.max_memory_allocated())
        emit('workload_complete',n=n)
    finally:adapter.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--prefix',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--queries',type=int,nargs='+',default=[32,128,256,512])
    p.add_argument('--dataset',choices=['train','holdout'],required=True);p.add_argument('--predictor',type=Path)
    p.add_argument('--include-empty',action='store_true');p.add_argument('--tokens',type=Path,required=True)
    p.add_argument('--index-format',choices=['fp32','bf16_exact'],default='bf16_exact')
    p.add_argument('--repeats',type=int,default=6);a=p.parse_args()
    assert a.repeats>=6 and all(q>1 for q in a.queries)
    seal=hashlib.sha256(a.predictor.read_bytes()).hexdigest() if a.predictor else None
    if a.dataset=='holdout' and seal is None:raise ValueError('holdout requires a frozen predictor')
    for tid in affinity_snapshot():os.sched_setaffinity(int(tid),{0,1,2,3})
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    with a.output.open('x') as f:
        def emit(event,**fields):f.write(json.dumps(dict(event=event,time=time.time(),**fields))+'\n');f.flush()
        emit('started',predictor_sha256=seal,torch_version=torch.__version__,cuda=torch.version.cuda,
             parallel_info=torch.__config__.parallel_info(),
             args={k:[str(x) for x in v] if isinstance(v,list) else str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
        try:
            model=load_model(a.model_dir,emit)
            if a.include_empty:
                from types import SimpleNamespace
                from transformers.cache_utils import DynamicCache
                tokens=torch.load(a.tokens,weights_only=True).reshape(-1)[:512].tolist()
                empty=freeze_prefix(DynamicCache(config=model.config),SimpleNamespace(stores={}),
                                    SimpleNamespace(cpu_states={}),torch.tensor(tokens)[None],0)
                empty['hashes']=tree_hashes(empty);path=a.output.parent/'empty-prefix.pt'
                if path.exists():raise FileExistsError(path)
                torch.save(empty,path);measure(a,emit,model,path)
                empty['reserved_capacity']=1048576
                empty['hashes']=tree_hashes({k:v for k,v in empty.items() if k!='hashes'})
                path=a.output.parent/'empty-prefix-reserved1m.pt'
                torch.save(empty,path);measure(a,emit,model,path)
            for path in a.prefix:measure(a,emit,model,path)
            if seal:assert hashlib.sha256(a.predictor.read_bytes()).hexdigest()==seal
            emit('complete')
        except Exception as error:emit('failed',error=repr(error));raise


if __name__=='__main__':main()
