"""Count CPU annotations only; CUPTI mirrors them as GPU annotations too."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench.kimi_concurrent import interval_union


def summarize(path):
    with gzip.open(path,'rt') as f:events=json.load(f)['traceEvents']
    kernels=[r for r in events if r.get('cat')=='kernel' and r.get('ph')=='X']
    copies=[r for r in events if r.get('cat')=='gpu_memcpy' and r.get('ph')=='X']
    markers=[r for r in events if r.get('cat')=='user_annotation' and r.get('ph')=='X'
             and r.get('name','').startswith('prefetch_layer_')]
    result=[]
    for marker in markers:
        start=marker['ts'];end=start+marker['dur']
        ids={r.get('args',{}).get('External id') for r in events if r.get('cat')=='cpu_op' and r.get('ph')=='X'
             and start<=r['ts'] and r['ts']+r['dur']<=end};ids.discard(None)
        matches=[r for r in copies if r.get('args',{}).get('External id') in ids]
        spans=[];names=set()
        for copy in matches:
            for kernel in kernels:
                a=max(copy['ts'],kernel['ts']);b=min(copy['ts']+copy['dur'],kernel['ts']+kernel['dur'])
                if a<b:spans.append((a,b));names.add(kernel['name'])
        result.append(dict(layer=marker['name'],copies=len(matches),overlap_us=interval_union(spans),
                           overlapping_kernel_names=sorted(names)))
    assert len(result)==7 and all(r['copies']==2 for r in result)
    return dict(trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),layers=result,
        layers_with_device_overlap=sum(r['overlap_us']>0 for r in result),
        total_overlap_us=sum(r['overlap_us'] for r in result),
        note='CPU annotations identify seven layers; duplicate gpu_user_annotation events are not counted as new layers.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trace',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=summarize(a.trace)
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
