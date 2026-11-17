"""Completeness/reproducibility audit for simulator profiling; does not fit a simulator."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


def quantile(xs,p):
    xs=sorted(xs);i=(len(xs)-1)*p
    return xs[int(i)]+(xs[math.ceil(i)]-xs[int(i)])*(i-int(i))


def key(cfg):return json.dumps(cfg,sort_keys=True)


def read(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def audit(run):
    assert (run/'status').read_text().strip()=='COMPLETE','Batch incomplete'
    for line in (run/'source.sha256').read_text().splitlines():
        digest,name=line.split('  ',1);assert hashlib.sha256((run/name).read_bytes()).hexdigest()==digest,name
    suites={name:read(run/(name+'.jsonl')) for name in ('base-a','base-b','holdout','resident')}
    repeat=run.parent/'resident-repeat-v2'
    assert (repeat/'status').read_text().strip()=='COMPLETE','Resident repeat incomplete'
    for line in (repeat/'source.sha256').read_text().splitlines():
        digest,name=line.split('  ',1);assert hashlib.sha256((repeat/name).read_bytes()).hexdigest()==digest,name
    suites['resident-repeat']=read(repeat/'resident.jsonl')
    control=run.parent/'resident-repeat'
    assert (control/'status').read_text().strip()=='COMPLETE'
    for line in (control/'source.sha256').read_text().splitlines():
        digest,name=line.split('  ',1);assert hashlib.sha256((control/name).read_bytes()).hexdigest()==digest,name
    suites['resident-control']=read(control/'resident.jsonl')
    expected={'base-a':26,'base-b':26,'holdout':5,'resident':8,'resident-repeat':8,'resident-control':8}
    counts={};maps={};sample_count=0;timeline_count=0;trace_files=[]
    for name,rows in suites.items():
        assert rows[0]['event']=='started' and rows[-1]['event']=='complete',name
        repeats=rows[0]['args']['repeats'];records={}
        for event,nvariants in [('case',15),('components',10)]:
            cases=[r for r in rows if r['event']==event];assert len(cases)==expected[name],(name,event,len(cases))
            assert len({key(r['config']) for r in cases})==len(cases)
            for r in cases:
                assert len(r['samples'])==nvariants
                assert len(r['order'])==repeats
                assert all(set(o)==set(r['samples']) and len(o)==nvariants for o in r['order'])
                for variant,samples in r['samples'].items():
                    assert len(samples)==repeats and [s['round'] for s in samples]==list(range(repeats))
                    xs=[s['ms'] for s in samples];assert all(math.isfinite(t) and t>0 for t in xs)
                    assert r['summaries'][variant]['p50_ms']==quantile(xs,.5)
                    assert r['summaries'][variant]['p95_ms']==quantile(xs,.95)
                    sample_count+=len(xs)
                if event=='case':records[key(r['config'])]=r
        maps[name]=records
        timeline_count+=sum(r['event']=='timeline' for r in rows)
        trace_files += [str((repeat if name=='resident-repeat' else control if name=='resident-control' else run)/r['path']) for r in rows if r['event']=='trace']
        counts[name]=dict(cases=len(records),elapsed_seconds=rows[-1]['elapsed_seconds'],
                         events=dict(Counter(r['event'] for r in rows)))
    comparisons=[]
    assert set(maps['base-a'])==set(maps['base-b'])
    for cfg,a in maps['base-a'].items():
        b=maps['base-b'][cfg];assert a['geometry']==b['geometry']
        for variant in a['samples']:
            p=a['summaries'][variant]['p50_ms'];q=b['summaries'][variant]['p50_ms']
            comparisons.append(dict(config=a['config'],variant=variant,a_ms=p,b_ms=q,
                                    relative_difference=abs(q-p)/p,p95_over_p50_a=a['summaries'][variant]['p95_ms']/p,
                                    p95_over_p50_b=b['summaries'][variant]['p95_ms']/q))
    assert not set(maps['holdout']) & set(maps['base-a'])
    residency=[]
    for cfg,r in maps['resident'].items():
        a=maps['base-a'][cfg];b=maps['base-b'][cfg]
        assert r['geometry']==a['geometry']
        for variant in r['samples']:
            ref=statistics.mean([a['summaries'][variant]['p50_ms'],b['summaries'][variant]['p50_ms']])
            residency.append(dict(config=r['config'],variant=variant,standalone_mean_p50_ms=ref,
                                  resident_p50_ms=r['summaries'][variant]['p50_ms'],
                                  ratio=r['summaries'][variant]['p50_ms']/ref))
    model=[r for r in suites['resident'] if r['event']=='model_decode'];assert len(model)==10
    for r in model:
        assert len(r['samples'])==30 and len(r['dispatch'])==7
        for d in r['dispatch']:
            assert d['cpu_tokens']+d['gpu_tokens']==d['selected_tokens'] and d['full_history_tokens']==8193
        assert r['summary']['p50_ms']==quantile([s['ms'] for s in r['samples']],.5)
        sample_count+=len(r['samples'])
    model_trace=[r for r in suites['resident'] if r['event']=='activity_profile'];assert len(model_trace)==1
    assert model_trace[0]['gpu_activity_event_count']>0
    trace_files.append(str(run/Path(model_trace[0]['trace']).name))
    repeated_model=[r for r in suites['resident-repeat'] if r['event']=='model_decode']
    assert len(repeated_model)==10
    byvariant={r['variant']:r for r in repeated_model}
    model_repeats=[]
    for r in model:
        other=byvariant[r['variant']];assert len(other['samples'])==30 and len(other['dispatch'])==7
        a=r['summary']['p50_ms'];b=other['summary']['p50_ms']
        assert b==quantile([x['ms'] for x in other['samples']],.5)
        model_repeats.append(dict(variant=r['variant'],a_ms=a,b_ms=b,relative_difference=abs(b-a)/a,
                                 top1_equal=r['top1']==other['top1']))
        sample_count+=len(other['samples'])
    selections=[r for r in suites['resident-repeat'] if r['event']=='model_selection']
    assert len(selections)==10
    for rec in selections:
        assert len(rec['selections'])==7
        for sel,d in zip(rec['selections'],rec['dispatch']):
            assert sel['layer']==d['layer'] and sel['history']==8193
            assert len(sel['blocks'])==len(set(sel['blocks']))
            count=sum(min(8193,(b+1)*128)-b*128 for b in sel['blocks'])
            assert count==d['selected_tokens']
    inp=[next(r for r in suites[k] if r['event']=='model_input') for k in ('resident','resident-repeat')]
    assert inp[0]['input_sha256']==inp[1]['input_sha256'] and inp[0]['tokens']==inp[1]['tokens']
    repeated_trace=next(r for r in suites['resident-repeat'] if r['event']=='activity_profile')
    assert repeated_trace['gpu_activity_event_count']>0
    trace_files.append(str(repeat/Path(repeated_trace['trace']).name))
    control_model=[r for r in suites['resident-control'] if r['event']=='model_decode'];assert len(control_model)==10
    control_trace=next(r for r in suites['resident-control'] if r['event']=='activity_profile')
    assert control_trace['gpu_activity_event_count']>0
    trace_files.append(str(control/Path(control_trace['trace']).name))
    for r in control_model:
        assert len(r['samples'])==30 and len(r['dispatch'])==7
        sample_count+=len(r['samples'])
    for name in trace_files:assert Path(name).is_file(),name
    resident_repeat=[]
    for cfg,a in maps['resident'].items():
        b=maps['resident-repeat'][cfg];assert a['geometry']==b['geometry']
        for v in a['samples']:
            x=a['summaries'][v]['p50_ms'];y=b['summaries'][v]['p50_ms']
            resident_repeat.append(dict(config=a['config'],variant=v,a_ms=x,b_ms=y,relative_difference=abs(y-x)/x))
    fixed=run.parent/'fixed-stages'
    assert (fixed/'status').read_text().strip()=='COMPLETE'
    for line in (fixed/'source.sha256').read_text().splitlines():
        digest,name=line.split('  ',1);assert hashlib.sha256((fixed/name).read_bytes()).hexdigest()==digest,name
    stages=read(fixed/'stages.jsonl');assert stages[-1]['event']=='complete'
    costs=next(r for r in stages if r['event']=='fixed_costs')
    assert len(costs['samples'])==3 and all(len(v)==100 for v in costs['samples'].values())
    for name,rr in costs['samples'].items():assert costs['summaries'][name]['p50_ms']==quantile([x['ms'] for x in rr],.5)
    assert sum(r['event']=='adapter_timeline' for r in stages)==6
    sample_count+=300
    groups={} 
    for op in ('adapter','packed_serial','packed_concurrent'):
        rr=[r for r in comparisons if r['variant'].startswith(op+'/')]
        errors=[r['relative_difference'] for r in rr]
        groups[op]=dict(points=len(rr),median_relative_difference=statistics.median(errors),
                        maximum_relative_difference=max(errors),within_10percent=sum(x<=.1 for x in errors))
    return dict(status='coverage_complete',source_hashes_verified=True,counts=counts,
                raw_timing_sample_count=sample_count,timeline_count=timeline_count,trace_files=trace_files,
                cross_process_reproducibility=groups,cross_process_comparisons=comparisons,
                all_points_repeatable_within_10percent=all(r['relative_difference']<=.1 for r in comparisons),
                residency_comparisons=residency,resident_repeat_comparisons=resident_repeat,model_decode=model,model_profile=model_trace[0],model_repeat_comparisons=model_repeats,model_selection=selections,additional_resident_control_model=control_model,fixed_stage_costs=costs['summaries'],adapter_diagnostic_timelines=6,
                limitations=['bounded envelope through128K synthetic KV and8K real-model teacher-forced replay; no1M',
                             'not a simulator and no guarantee of hardware-equivalent predictions',
                             '30-point p95 is empirical; rare tails are not characterized',
                             'eviction is an attempted cache perturbation, not hardware-verified cold state',
                             'thread-entry affinity probes do not guarantee disjoint internal OpenMP pools',
                             'trace and manual stage windows are instrumented, separate from latency samples',
                             'hardware memory/PCIe counters and scheduler traces are not collected; no exact causal attribution'])


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.run)
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')

if __name__=='__main__':main()
