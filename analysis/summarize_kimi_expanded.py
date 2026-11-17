"""Descriptive measured costs and repeat variability; never a simulator gate."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analysis.kimi_sim_predict import read,quantile
from analysis.kimi_expanded_simulator import sha


def summarize(paths):
    out=[];references=[]
    for path in paths:
        rows=read(path);start=rows[0];groups=defaultdict(list)
        for r in rows:
            if r['event']=='trajectory':groups[r['workload'],r['n'],r['config']['name']].append(r)
            elif r['event']=='numeric_reference':references.append(dict(path=str(path),workload=r['workload'],config=r['config'],comparison=r['comparison']))
        for (w,n,name),rr in groups.items():
            xs=[s['ms'] for r in rr for s in r['samples']]
            medians=[statistics.median(s['ms'] for s in r['samples']) for r in rr]
            out.append(dict(path=str(path),dataset=start['args']['dataset'],workload=w,n=n,
                threads=start['args']['threads'],config=rr[0]['config'],repeats=len(rr),tokens=len(xs),
                p50_ms=statistics.median(xs),p95_ms=quantile(xs,.95),
                repeat_p50_min=min(medians),repeat_p50_max=max(medians),
                repeat_p50_relative_span=(max(medians)-min(medians))/statistics.median(medians),
                peak_allocated_bytes=max(r['peak_allocated'] for r in rr)))
    groups=defaultdict(list)
    for r in out:groups[r['dataset'],r['workload'],r['n'],r['config']['fraction']].append(r)
    winners=[min(rr,key=lambda r:r['p50_ms']) for rr in groups.values()]
    return dict(paths=out,measured_winners=winners,numeric_references=references,
                inputs=[dict(path=str(p),sha256=sha(p)) for p in paths],
                scope='descriptive only; measured winners do not establish independent prediction accuracy or statistical significance')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x') as f:json.dump(summarize(a.input),f,indent=2);f.write('\n')
