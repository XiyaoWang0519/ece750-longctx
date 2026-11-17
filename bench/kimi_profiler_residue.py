"""Fresh-process sham vs CUPTI carryover controls, with resident real weights."""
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
from bench.kimi_concurrent import Spans,save_trace,check_affinity
from bench.kimi_sim_frozen import restore_prefix,tree_hashes,tensor_hash,compare
from bench.kimi_sim_profile import load_model,sample,affinity_snapshot
from kvoffload.kimi_capacity import KimiCapacityOffload
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--intervention',choices=['profiler','sham'],required=True)
    a=p.parse_args()
    for tid in affinity_snapshot():os.sched_setaffinity(int(tid),{0,1,2,3})
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    assert os.environ.get('OMP_WAIT_POLICY')=='PASSIVE'
    with a.output.open('x') as f:
        def emit(event,**fields):f.write(json.dumps(dict(event=event,time=time.time(),**fields))+'\n');f.flush()
        emit('started',intervention=a.intervention,affinity=affinity_snapshot(),parallel_info=torch.__config__.parallel_info())
        with torch.inference_mode(False):
            model=load_model(Path('/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551'),emit)
        snapshot=torch.load(a.artifacts/'train16k-prefix.pt',weights_only=True)
        assert snapshot['hashes']==tree_hashes({k:v for k,v in snapshot.items() if k!='hashes'})
        n=snapshot['n'];steps=16;ids=snapshot['ids'].cuda()
        selector=CapacityMicroBoundSelector(n+steps,fraction=.1)
        adapter=KimiCapacityOffload(model,n+steps,query_tile=256,key_tile=4096,decode_backend='split',
                                  decode_key_tile=4096,selector=selector,split_worker_cpus=(6,7,8,9))
        def forward(step,cache):
            return model(ids[:,n+step:n+step+1],past_key_values=cache,use_cache=True,logits_to_keep=1,
                         position_ids=torch.tensor([[n+step]],device='cuda'),
                         attention_mask={'full_attention':None,'linear_attention':None}).logits
        outputs={};rng=random.Random(41105)
        variants=[(1.,0.,'serial'),(1.,.25,'concurrent'),(.1,.25,'concurrent')]
        try:
            for phase in ('before','after_spans','after_intervention'):
                emit('phase_start',phase=phase)
                for rep in range(-1,6):
                    order=list(variants);rng.shuffle(order)
                    for fraction,share,execution in order:
                        cache=restore_prefix(snapshot,model,adapter,selector)
                        selector.fraction=fraction;adapter.split_cpu_share=share;adapter.split_execution=execution
                        logits=[];timings=[]
                        for step in range(steps):
                            result=[];timings.append(sample(lambda:result.append(forward(step,cache))))
                            logits.append(result[0].detach())
                        value=torch.cat(logits,1).cpu();key=f'{fraction}/{share}/{execution}'
                        if key in outputs:assert compare(outputs[key],value)['bit_equal']
                        else:outputs[key]=value
                        if rep>=0:emit('trajectory',phase=phase,variant=key,repeat=rep,samples=timings,
                                       logits_sha256=tensor_hash(value))
                emit('phase_end',phase=phase,affinity=check_affinity())
                if phase=='after_intervention':break
                for fraction in (.1,1.):
                    cache=restore_prefix(snapshot,model,adapter,selector)
                    selector.fraction=fraction;adapter.split_cpu_share=.25;adapter.split_execution='concurrent'
                    if phase=='after_spans' and a.intervention=='profiler':
                        path=a.output.parent/f'residue-{fraction}.json.gz'
                        emit('profiler_intervention',fraction=fraction,**save_trace(lambda:forward(0,cache),adapter,path))
                    else:
                        observer=Spans();adapter.split_observer=observer
                        forward(0,cache);torch.cuda.synchronize();adapter.split_observer=None
                        emit('sham_intervention',phase=phase,fraction=fraction,spans=observer.rows)
            torch.save(outputs,a.output.with_suffix('.pt'))
            emit('complete')
        except Exception as ex:emit('failed',error=repr(ex));raise
        finally:adapter.close()


if __name__=='__main__':main()
