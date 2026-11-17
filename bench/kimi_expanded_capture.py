"""Capture real long-context states without consuming held-out decode timings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_profile import load_model,affinity_snapshot
from bench.kimi_sim_frozen import freeze_prefix,tree_hashes,tree_copy
from kvoffload.kimi_capacity import KimiCapacityOffload,CpuLatents
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector


def restore_capture_snapshot(snapshot,model,adapter,selector,device):
    from transformers.cache_utils import DynamicCache
    cache=DynamicCache(config=model.config);position=snapshot['n']
    assert len(cache.layers)==len(snapshot['cache'])
    for layer,state in zip(cache.layers,snapshot['cache']):layer.__dict__.update(tree_copy(state,device))
    for idx,state in snapshot['stores'].items():
        store=CpuLatents(adapter.capacity,state['latent'].shape[1],state['shared'].shape[1],state['latent'].dtype,
                         torch.device(device).type=='cuda')
        store.latent[:position].copy_(state['latent']);store.shared[:position].copy_(state['shared']);store.length=position
        adapter.stores[idx]=store
    selector.cpu_states=tree_copy(snapshot['selector'],'cpu')
    rows=(adapter.capacity+selector.micro.block_size-1)//selector.micro.block_size
    for state in selector.cpu_states.values():
        assert state['length']==position
        for key,fill in [('lo',torch.inf),('hi',-torch.inf)]:
            old=state[key]
            if old.shape[0]<rows:
                state[key]=torch.cat((old,torch.full((rows-old.shape[0],old.shape[1]),fill,dtype=old.dtype)))
            else:state[key]=old[:rows]
    return cache


@torch.inference_mode()
def run(a,emit):
    from transformers import AutoTokenizer
    from transformers.cache_utils import DynamicCache
    lengths=sorted(set(a.lengths));capacity=max(lengths)+a.steps
    if min(lengths)<1 or capacity>1048576 or a.steps<1:
        raise ValueError('prefix plus decode must fit the 1M token budget')
    for n in lengths:
        if (a.artifacts/f'{a.name}-{n}.pt').exists():raise FileExistsError(n)
    tokenizer=AutoTokenizer.from_pretrained(a.model_dir,trust_remote_code=True)
    text=a.corpus.read_text()[a.offset:]
    base=tokenizer.encode(text,add_special_tokens=False)
    if not base:raise ValueError('empty token source')
    tokens=(base*((capacity+len(base)-1)//len(base)))[:capacity]
    emit('input',corpus_sha256=hashlib.sha256(a.corpus.read_bytes()).hexdigest(),
         source_tokens=len(base),repeated=capacity>len(base),total_tokens=capacity,
         token_sha256=hashlib.sha256(torch.tensor(tokens).numpy().tobytes()).hexdigest())
    model=load_model(a.model_dir,emit);ids=torch.tensor(tokens,device='cuda')[None]
    selector=CapacityMicroBoundSelector(capacity,fraction=.1)
    adapter=KimiCapacityOffload(model,capacity,query_tile=256,key_tile=4096,
        decode_backend='split',decode_key_tile=4096,selector=selector,prefill_backend=a.prefill)
    cache=DynamicCache(config=model.config);position=0
    if a.resume is not None:
        snapshot=torch.load(a.resume,weights_only=True)
        assert snapshot['hashes']==tree_hashes({k:v for k,v in snapshot.items() if k!='hashes'})
        position=snapshot['n'];assert position<min(lengths)
        assert torch.equal(snapshot['ids'],ids[:,:snapshot['ids'].shape[1]].cpu()),'resume token mismatch'
        cache=restore_capture_snapshot(snapshot,model,adapter,selector,'cuda')
        emit('resume_verified',path=str(a.resume),n=position,hashes=snapshot['hashes'])
        del snapshot
    try:
        for target in lengths:
            begin=time.perf_counter()
            while position<target:
                end=min(position+512,target)
                model(ids[:,position:end],past_key_values=cache,use_cache=True,logits_to_keep=1,
                      position_ids=torch.arange(position,end,device='cuda')[None],
                      attention_mask={'full_attention':None,'linear_attention':None})
                position=end
                if position%8192==0 or position==target:
                    torch.cuda.synchronize()
                    emit('prefill_progress',tokens=position,allocated=torch.cuda.memory_allocated(),
                         peak_allocated=torch.cuda.max_memory_allocated())
            snapshot=freeze_prefix(cache,adapter,selector,ids[:,:target+a.steps],target)
            snapshot['hashes']=tree_hashes(snapshot)
            path=a.artifacts/f'{a.name}-{target}.pt'
            torch.save(snapshot,path)
            digest=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1048576),b''):digest.update(block)
            emit('captured',n=target,path=str(path),sha256=digest.hexdigest(),
                 bytes=path.stat().st_size,segment_seconds=time.perf_counter()-begin,
                 decode_timing_collected=False)
            del snapshot
    finally:adapter.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--name',required=True);p.add_argument('--lengths',type=int,nargs='+',required=True)
    p.add_argument('--offset',type=int,default=0);p.add_argument('--steps',type=int,default=32)
    p.add_argument('--prefill',choices=['reference','flash_tiled'],default='reference')
    p.add_argument('--resume',type=Path)
    a=p.parse_args();a.artifacts.mkdir(parents=True,exist_ok=True)
    for tid in affinity_snapshot():os.sched_setaffinity(int(tid),{0,1,2,3})
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    with a.output.open('x') as f:
        def emit(event,**fields):
            f.write(json.dumps(dict(event=event,time=time.time(),**fields))+'\n');f.flush()
        emit('started',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
        try:run(a,emit);emit('complete')
        except Exception as error:emit('failed',error=repr(error));raise


if __name__=='__main__':main()
