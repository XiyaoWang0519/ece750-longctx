"""Audit frozen-state correctness, prediction gates and scheduling interventions."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import math

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_frozen import tree_hashes, compare
from analysis.kimi_sim_predict import read, quantile


def source_audit(root):
    result=[]
    for manifest in sorted(root.glob('*/source.sha256')):
        for line in manifest.read_text().splitlines():
            digest,name=line.split('  ',1)
            assert hashlib.sha256((manifest.parent/name).read_bytes()).hexdigest()==digest,str(manifest.parent/name)
        status=manifest.parent/'status'
        result.append(dict(run=manifest.parent.name,hashes_verified=True,
                           status=status.read_text().strip() if status.exists() else 'not_archived'))
    return result


def coverage(root):
    result=[]
    for path in sorted(root.glob('*/*.jsonl')):
        if path.name not in ('capture.jsonl','validate.jsonl','replay.jsonl') and path.parent.name not in ('schedule-r1','context-confirmation-r1'):continue
        rows=read(path);args=rows[0]['args'];sample_count=0;trajectories=defaultdict(list)
        cases=[r for r in rows if r['event']=='case']
        for r in cases:
            for name,samples in r['samples'].items():
                assert len(samples)==args['repeats']
                xs=[x['ms'] for x in samples];assert all(math.isfinite(t) and t>0 for t in xs)
                assert r['summaries'][name]['p50_ms']==statistics.median(xs)
                assert r['summaries'][name]['p95_ms']==quantile(xs,.95)
                sample_count+=len(xs)
            if args.get('isolate_pools'):
                masks=r['affinity_after_warmup']
                assert all(set(v) in (set(range(4)),set(range(6,10))) for v in masks.values())
                assert sum(v==list(range(4)) for v in masks.values())>=4
                assert sum(v==list(range(6,10)) for v in masks.values())>=4
        for r in rows:
            if r['event']=='trajectory':
                assert len(r['samples'])==16
                # Python versions differ in compensated sum implementation.
                assert math.isclose(r['total_ms'],sum(s['ms'] for s in r['samples']),rel_tol=1e-12,abs_tol=1e-9)
                assert all(math.isfinite(s['ms']) and s['ms']>0 for s in r['samples'])
                trajectories[(r['workload'],r['variant'])].append(r['repeat']);sample_count+=16
        for reps in trajectories.values():assert sorted(reps)==list(range(6))
        if path.name in ('capture.jsonl','validate.jsonl'):
            expected=12 if args['mode']=='capture' else 18 if args.get('envelope')=='long' else 24
            assert len(trajectories)==expected
        if path.name=='replay.jsonl':
            expected=(16 if args['dataset']=='train' else 32)+(10 if args.get('derived_calibration') else 0)
            assert len(cases)==expected,(path,len(cases),expected)
        result.append(dict(path=str(path.relative_to(root)),cases=len(cases),trajectory_variants=len(trajectories),
                           clean_samples=sample_count,isolated_pools_verified=args.get('isolate_pools',False)))
    return result


def scheduler(root):
    runs={}
    for path in sorted((root/'schedule-r1').glob('*.jsonl')):
        rr=read(path);cases={}
        for r in rr:
            if r['event']!='case':continue
            for name,ss in r['samples'].items():
                assert len(ss)==100
                assert r['summaries'][name]['p50_ms']==statistics.median(x['ms'] for x in ss)
                assert r['summaries'][name]['p95_ms']==quantile([x['ms'] for x in ss],.95)
            for order in r['order']:assert len(order)==6 and set(order)==set(r['samples'])
            before,after=r['scheduler_before'],r['scheduler_after']
            common=set(before)&set(after)
            cpu=sum(after[t]['run_ns']-before[t]['run_ns'] for t in common)/1e6
            wait=sum(after[t]['wait_ns']-before[t]['wait_ns'] for t in common)/1e6
            wall=sum(x['ms'] for ss in r['samples'].values() for x in ss)
            cases[f"{r['n']}/{r['fraction']}"]=dict(summaries=r['summaries'],
                scheduler_all_threads_cpu_ms=cpu,scheduler_all_threads_runqueue_wait_ms=wait,
                clean_samples_wall_sum_ms=wall,
                scope='scheduler window includes warmup and bookkeeping; totals are diagnostic, not additive latency')
        runs[path.stem]=dict(cases=cases,environment=rr[0])
    comparisons=[]
    for repeat in (0,1):
        baseline=runs.get(f'default-{repeat}')
        if not baseline:continue
        for mode in ('passive','shortgil','passive-shortgil','single'):
            current=runs.get(f'{mode}-{repeat}')
            if not current:continue
            for case,a in baseline['cases'].items():
                b=current['cases'][case]
                for variant,ref in a['summaries'].items():
                    val=b['summaries'][variant]
                    comparisons.append(dict(repeat=repeat,mode=mode,case=case,variant=variant,
                                            baseline_p50=ref['p50_ms'],p50=val['p50_ms'],p50_ratio=val['p50_ms']/ref['p50_ms'],
                                            baseline_p95=ref['p95_ms'],p95=val['p95_ms']))
    context=[]
    for path in sorted((root/'context-confirmation-r1').glob('*.jsonl')):
        rr=read(path)
        for r in rr:
            if r['event']=='case':
                assert all(len(ss)==200 for ss in r['samples'].values())
                context.append(dict(run=path.stem,n=r['n'],fraction=r['fraction'],summaries=r['summaries']))
    return dict(runs=runs,comparisons=comparisons,context_confirmation=context)


def numerics(root,capture_name='capture-r1',validation_name='model-validation-r1',artifact_dir='artifacts'):
    capture=read(root/capture_name/'capture.jsonl');validation=read(root/validation_name/'validate.jsonl')
    def byevent(rows,event):return {(r['workload'],r.get('variant')):r for r in rows if r['event']==event}
    prefixes=[byevent(rows,'prefix_verified') for rows in (capture,validation)]
    assert prefixes[0].keys()==prefixes[1].keys()
    for key in prefixes[0]:assert prefixes[0][key]['hashes']==prefixes[1][key]['hashes']
    result=[]
    for name in sorted({r['workload'] for r in capture if r['event']=='trajectory'}):
        a=torch.load(root/capture_name/f'{name}-logits.pt',weights_only=True)
        b=torch.load(root/validation_name/f'{name}-logits.pt',weights_only=True)
        assert a.keys()==b.keys()
        for v in a:result.append(dict(workload=name,variant=v,**compare(a[v],b[v])))
    # Diagnostic query values, selected blocks and MoE routes can be compared
    # across all four workloads even where capture collected no timing/logits.
    a,b=[byevent(rows,'diagnostic') for rows in (capture,validation)];diagnostics=[]
    assert a.keys()==b.keys()
    for key in a:
        diagnostics.append(dict(workload=key[0],variant=key[1],
            query_hashes_equal=[x['query_sha256'] for x in a[key]['selections']]==[x['query_sha256'] for x in b[key]['selections']],
            blocks_equal=[x['blocks'] for x in a[key]['selections']]==[x['blocks'] for x in b[key]['selections']],
            routes_equal=a[key]['routes']==b[key]['routes'],logits_hash_equal=a[key]['logits_sha256']==b[key]['logits_sha256']))
    counterfactual=[]
    for (workload,variant),row in b.items():
        fraction,share=variant.split('/')
        if share=='0.0':continue
        baseline=b[(workload,fraction+'/0.0')]
        counterfactual.append(dict(workload=workload,variant=variant,
            selected_block_changes=sum(x['blocks']!=y['blocks'] for x,y in zip(baseline['selections'],row['selections'])),
            selected_layer_steps=len(row['selections']),
            expert_set_changes=sum([sorted(e) for e in x['experts']]!=[sorted(e) for e in y['experts']]
                                   for x,y in zip(baseline['routes'],row['routes'])),expert_layer_steps=len(row['routes'])))
    within=[]
    for label,rows in [('capture',capture),('validation',validation)]:
        for r in rows:
            if r['event']=='within_process_numerics':within.extend(dict(run=label,workload=r['workload'],**x) for x in r['comparisons'])
    artifacts=[]
    for path in sorted((root/artifact_dir).glob('*.pt')):
        state=torch.load(path,weights_only=True)
        assert tree_hashes({k:v for k,v in state.items() if k!='hashes'})==state['hashes']
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(16*1024*1024),b''):digest.update(chunk)
        artifacts.append(dict(name=path.name,bytes=path.stat().st_size,sha256=digest.hexdigest(),tensors=len(state['hashes'])))
    return dict(prefix_hashes_equal=True,cross_process_logits=result,diagnostics=diagnostics,
                counterfactual_workload_changes=counterfactual,
                within_process=within,artifacts=artifacts,
                all_replays_bit_equal=all(r['bit_equal'] for r in result+within) and
                all(all(r[k] for k in ('query_hashes_equal','blocks_equal','routes_equal','logits_hash_equal')) for r in diagnostics))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=dict(sources=source_audit(a.root),coverage=coverage(a.root),numerics=numerics(a.root),scheduling=scheduler(a.root))
    if (a.root/'long-validation-r1/validate.jsonl').exists():
        result['long_numerics']=numerics(a.root,'long-capture-r1','long-validation-r1','artifacts-long')
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')

if __name__=='__main__':main()
