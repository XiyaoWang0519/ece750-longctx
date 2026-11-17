"""Measure exact real-model layer artifacts in independent CUDA processes."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_frozen import tree_hashes, geometry, compare
from bench.kimi_sim_profile import Packed, measure_variants, stats, affinity_snapshot
from kvoffload.kimi_cpu_attention import prepare_absorbed_query, project_latent_output
from kvoffload.kimi_split import split_decode


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dataset',choices=['train','holdout','all'],required=True)
    p.add_argument('--seed',type=int,default=6601);p.add_argument('--repeats',type=int,default=60)
    p.add_argument('--gil-us',type=int,default=5000)
    p.add_argument('--expected-artifacts',type=int,default=32)
    p.add_argument('--order',choices=['interleaved','blocked'],default='interleaved')
    p.add_argument('--isolate-pools',action='store_true')
    p.add_argument('--derived-calibration',action='store_true')
    a=p.parse_args()
    if a.isolate_pools:
        for tid in affinity_snapshot():os.sched_setaffinity(int(tid),set(range(4)))
    else:os.sched_setaffinity(0,set(range(12)))
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    sys.setswitchinterval(a.gil_us/1e6)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        def emit(event,**kw):f.write(json.dumps(dict(event=event,time=time.time(),**kw))+'\n');f.flush()
        emit('started',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
             affinity=affinity_snapshot(),wait_policy=os.environ.get('OMP_WAIT_POLICY','default'),gil_interval=sys.getswitchinterval())
        paths=sorted(a.artifacts.glob('*-f*-s*-l*.pt'));assert len(paths)==a.expected_artifacts
        rng=random.Random(a.seed);rng.shuffle(paths)
        work=[(p,None) for p in paths]
        if a.derived_calibration:
            assert a.dataset=='train'
            for path in paths:
                if path.name=='train16k-f1.0-s0-l3.pt':
                    work.extend((path,n) for n in (1024,2048,3072,6144,8192,8193,10240,12288,12289,14336))
        for path,derived_n in work:
            state=torch.load(path,weights_only=True)
            if a.dataset!='all' and state['dataset']!=a.dataset:continue
            assert tree_hashes({k:v for k,v in state.items() if k!='hashes'})==state['hashes']
            c,s=state['latent'].pin_memory(),state['shared'].pin_memory();pos=state['positions']
            artifact_name=path.name
            if derived_n is not None:
                c,s=c[:derived_n],s[:derived_n];pos=torch.arange(derived_n)
                artifact_name=path.stem+f'-prefix{derived_n}.derived'
            module=SimpleNamespace(**state['config'],kv_b_proj=SimpleNamespace(weight=state['weight'].cuda()))
            q=state['query'].cuda();store=SimpleNamespace(latent=c,shared=s,length=len(c))
            packed=Packed(c,s,pos,4,'shared',750,worker_cpus=range(6,10) if a.isolate_pools else None)
            packed.ql,packed.qs=prepare_absorbed_query(module,q)
            if derived_n is not None:
                state['reference_output']=split_decode(module,q,store,cpu_share=0.,selected_positions=pos).cpu()
            variants={};checks=[]
            for share in (0.,.25,1.):
                variants[f'adapter/{share}']=lambda sh=share:split_decode(module,q,store,cpu_share=sh,selected_positions=pos)
                for mode in ('serial','concurrent'):
                    variants[f'packed_{mode}/{share}']=lambda sh=share,par=mode=='concurrent':packed.run(sh,par)
                ref=variants[f'adapter/{share}']()
                if share==0:assert torch.equal(ref.cpu(),state['reference_output'])
                for mode in ('serial','concurrent'):
                    out,_=variants[f'packed_{mode}/{share}']()
                    projected=project_latent_output(module,out,q.dtype).cpu()
                    check=compare(ref.cpu(),projected)
                    assert check['relative_l2']<.01,check
                    checks.append(dict(share=share,mode=mode,**check))
            # Force both OpenMP teams to exist before verifying allowed masks.
            packed.run(1.,False);packed.run(1.,True);torch.cuda.synchronize()
            masks=affinity_snapshot()
            if a.isolate_pools:
                assert all(set(v) in (set(range(4)),set(range(6,10))) for v in masks.values()),masks
                assert masks[str(packed.worker['tid'])]==list(range(6,10))
                assert sum(v==list(range(4)) for v in masks.values())>=4,masks
                assert sum(v==list(range(6,10)) for v in masks.values())>=4,masks
            if a.order=='interleaved':
                samples,order=measure_variants(variants,a.repeats,8,rng)
            else:
                samples={};order=[];names=list(variants);rng.shuffle(names)
                for name in names:
                    ss,oo=measure_variants({name:variants[name]},a.repeats,8,rng)
                    samples.update(ss);order.extend(oo)
            emit('case',artifact=artifact_name,parent_artifact=path.name,derived_prefix=derived_n,
                 hashes=state['hashes'],actual_input_hashes=tree_hashes(dict(query=q,latent=c,shared=s,positions=pos)),
                 affinity_after_warmup=masks,workload=state['workload'],dataset=state['dataset'],
                 n=len(c),fraction=state['fraction'],step=state['step'],layer=state['config']['layer_idx'],
                 geometries={str(s):geometry(pos,s) for s in (0.,.25,1.)},checks=checks,
                 samples=samples,order=order,measurement_order=a.order,packed_geometry='gathered_contiguous',
                 summaries={k:stats([x['ms'] for x in v]) for k,v in samples.items()})
            packed.close();del packed,variants,module,store,q,c,s;torch.cuda.empty_cache()
        emit('complete')

if __name__=='__main__':main()
