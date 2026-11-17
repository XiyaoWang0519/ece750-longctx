"""Summarize the predeclared resident-model profiler/sham carryover control."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from analysis.kimi_concurrent_simulator import read,digest,quantile


def summarize(root):
    runs={};hashes={};all_equal=True;rng=np.random.default_rng(41105)
    for name in ('profiler','sham'):
        rows=read(root/(name+'.jsonl'));groups=defaultdict(list)
        for r in rows:
            if r['event']!='trajectory':continue
            assert len(r['samples'])==16
            groups[(r['phase'],r['variant'])].append(r)
            if r['variant'] in hashes:all_equal &= hashes[r['variant']]==r['logits_sha256']
            else:hashes[r['variant']]=r['logits_sha256']
        summaries=[];changes=[]
        for (phase,variant),rr in groups.items():
            assert sorted(r['repeat'] for r in rr)==list(range(6))
            xs=[s['ms'] for r in rr for s in r['samples']]
            summaries.append(dict(phase=phase,variant=variant,p50_ms=statistics.median(xs),p95_ms=quantile(xs,.95)))
        assert len(groups)==9
        for variant in sorted({v for phase,v in groups}):
            before=np.array([[s['ms'] for s in r['samples']] for r in groups[('after_spans',variant)]])
            after=np.array([[s['ms'] for s in r['samples']] for r in groups[('after_intervention',variant)]])
            # Resample trajectories as blocks, not individual correlated tokens.
            pre=np.median(before[rng.integers(0,6,(2000,6))].reshape(2000,-1),axis=1)
            post=np.median(after[rng.integers(0,6,(2000,6))].reshape(2000,-1),axis=1)
            changes.append(dict(variant=variant,relative_change=float(np.median(after)/np.median(before)-1),
                                trajectory_bootstrap_95pct=np.quantile(post/pre-1,[.025,.975]).tolist()))
        runs[name]=dict(source_sha256=digest(root/(name+'.jsonl')),clean_samples=864,summaries=summaries,changes=changes)
    assert all_equal,'same-input numeric drift across control phases/processes'
    return dict(runs=runs,same_variant_logits_all_phases_processes_bit_hash_equal=all_equal,
                interpretation='CPU+CUDA profiler changes later uninstrumented latency on this stack; observer-only sham is stable',
                action='keep every accepted clean timing process free of profiler; separate diagnostic processes',
                scope='resident16K prefix, full GPU0/parallel.25 and fine10 parallel.25; no claim about exact profiler internals')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with a.output.open('x') as f:json.dump(summarize(a.root),f,indent=2);f.write('\n')
