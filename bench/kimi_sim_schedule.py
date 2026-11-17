"""Controlled scheduling probes; fresh process per policy, no kernel changes."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_profile import Packed, geometry, measure_variants, stats, affinity_snapshot


def scheduler_snapshot():
    result = {}
    for path in Path('/proc/self/task').iterdir():
        try:
            run, wait, slices = map(int, (path/'schedstat').read_text().split())
            status = dict(line.split(':',1) for line in (path/'status').read_text().splitlines() if ':' in line)
            result[path.name] = dict(run_ns=run, wait_ns=wait, slices=slices,
                                    voluntary=int(status['voluntary_ctxt_switches']),
                                    involuntary=int(status['nonvoluntary_ctxt_switches']),
                                    affinity=sorted(os.sched_getaffinity(int(path.name))))
        except (FileNotFoundError, ProcessLookupError): pass
    return result


class ThreadTimeline:
    def __init__(self): self.rows=[]; self.origin=time.perf_counter_ns()
    @contextmanager
    def stage(self, name, cuda=False):
        begin=time.perf_counter_ns(); cpu=time.thread_time_ns(); tid=threading.get_native_id()
        yield
        self.rows.append(dict(stage=name, tid=tid, start_ms=(begin-self.origin)/1e6,
                              end_ms=(time.perf_counter_ns()-self.origin)/1e6,
                              thread_cpu_ms=(time.thread_time_ns()-cpu)/1e6))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--gil-us',type=int,default=5000)
    p.add_argument('--repeat-id',type=int,default=0)
    p.add_argument('--repeats',type=int,default=100)
    p.add_argument('--cases',choices=['calibrate','validate','diagnostic'],default='calibrate')
    p.add_argument('--order',choices=['interleaved','blocked'],default='interleaved')
    a=p.parse_args()
    os.sched_setaffinity(0,set(range(12)))
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;sys.setswitchinterval(a.gil_us/1e6)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        def emit(event,**kw):f.write(json.dumps(dict(event=event,time=time.time(),**kw))+'\n');f.flush()
        emit('started',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
             wait_policy=os.environ.get('OMP_WAIT_POLICY','default'),
             parallel_info=torch.__config__.parallel_info(),affinity=affinity_snapshot(),
             gil_interval=sys.getswitchinterval())
        configs={'calibrate':[(4096,.1),(16384,.1),(131072,.1),(131072,1.)],
                 'validate':[(32768,.1),(65536,1.)],
                 'diagnostic':[(16384,.1),(131072,.1)]}[a.cases]
        rng=random.Random(4100+a.repeat_id);rng.shuffle(configs)
        for n,fraction in configs:
            torch.manual_seed(750+n)
            c=torch.randn(n,512,dtype=torch.bfloat16).pin_memory()
            s=torch.randn(n,64,dtype=torch.bfloat16).pin_memory()
            pos,geo=geometry(n,128,fraction,750)
            packed=Packed(c,s,pos,a.threads,'shared',750)
            variants={f'{mode}/{share}':(lambda sh=share,par=mode=='concurrent':packed.run(sh,par))
                      for share in (0.,.25,1.) for mode in ('serial','concurrent')}
            # Validate exact input/algorithm equality before any clean timing.
            numerics=[]
            for sh in (0.,.25,1.):
                x=packed.run(sh,False);y=packed.run(sh,True);torch.cuda.synchronize()
                assert all(torch.equal(u,v) for u,v in zip(x,y))
                numerics.append(dict(share=sh,bit_equal=True))
            before=scheduler_snapshot()
            if a.order=='interleaved':
                samples,order=measure_variants(variants,a.repeats,10,rng)
            else:
                samples={};order=[];names=list(variants);rng.shuffle(names)
                for name in names:
                    ss,oo=measure_variants({name:variants[name]},a.repeats,10,rng)
                    samples.update(ss);order.extend(oo)
            after=scheduler_snapshot()
            emit('case',n=n,fraction=fraction,geometry=geo,numerics=numerics,order=order,samples=samples,
                 summaries={k:stats([r['ms'] for r in rows]) for k,rows in samples.items()},
                 scheduler_before=before,scheduler_after=after,worker=packed.worker)
            # Separate instrumented windows: scheduler stats, per-thread CPU time, wall stages.
            for sh in (.25,1.):
                for par in (False,True):
                    for rep in range(5):
                        timeline=ThreadTimeline();before=scheduler_snapshot()
                        packed.run(sh,par,timeline);torch.cuda.synchronize();after=scheduler_snapshot()
                        emit('timeline',n=n,fraction=fraction,share=sh,parallel=par,repeat=rep,
                             stages=timeline.rows,scheduler_before=before,scheduler_after=after)
            packed.close();del packed,c,s;torch.cuda.empty_cache()
        emit('complete')

if __name__=='__main__':main()
