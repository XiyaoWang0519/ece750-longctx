"""Frozen backend/thread/prefetch simulator; independent gates remain per path."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analysis.kimi_concurrent_simulator import fit_model,prediction,feature,hardware_signature
from analysis.kimi_sim_predict import block_geometry,quantile,read

KERNELS=['kvoffload/'+n+'.py' for n in ('kimi_capacity','kimi_split','kimi_cpu_attention',
    'kimi_latent','kimi_selective','kimi_microbound','kimi_microbound_capacity','kimi_prefetch','kimi_prefill','kimi_compact_index')]
SOURCES=['analysis/kimi_expanded_simulator.py','analysis/kimi_concurrent_simulator.py','analysis/kimi_sim_predict.py']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fingerprint(path):return {n:sha(path.parent/n) for n in KERNELS}
def family(c,t):return '/'.join(map(str,(t,c['backend'],c['fraction'],c['execution'],c['prefetch'],c['key_tile'])))


def runtime_signature(start):
    return dict({k:start[k] for k in ('torch_version','cuda','parallel_info')},
                index_format=start['args'].get('index_format','fp32'))


def schedule_features(c,g,n,step):
    packed_runs=sum(x['gpu_runs'] for x in g)/7 if c['backend']=='selected' else 0
    if c['backend']=='selected':
        # Selected packs fragmented CPU blocks into contiguous GPU storage.
        g=[dict(x,gpu_runs=int(x['gpu_tokens']>0),gpu_tiles=math.ceil(x['gpu_tokens']/c['key_tile'])) for x in g]
    eligible=sum(x['gpu_tokens']>c['key_tile'] for x in g) if c['prefetch'] else 0
    return feature(g,n,c['share'])+[int(step==0),packed_runs,eligible,eligible*int(step==0)]


def points(rows):
    start=rows[0];threads=start['args']['threads'];dataset=start['args']['dataset']
    traces={(r['workload'],r['n'],r['fraction']):r for r in rows if r['event']=='baseline_trace'}
    groups=defaultdict(list);configs={}
    for r in rows:
        if r['event']=='trajectory':
            c=r['config'];configs[c['name']]=c
            for step,s in enumerate(r['samples']):groups[(r['workload'],r['n'],c['name'],step)].append(s['ms'])
    out=[]
    for (workload,n,name,step),xs in groups.items():
        c=configs[name];base=traces[workload,n,c['fraction']]
        g=[block_geometry(r['blocks'],n+step+1,c['share'],tile=c['key_tile']) for r in base['selections'] if r['step']==step]
        assert len(g)==7
        out.append(dict(workload=workload,n=n,step=step,config=c,threads=threads,family=family(c,threads),fraction=c['fraction'],
            share=c['share'],dataset=dataset,x=schedule_features(c,g,n+step+1,step),samples=xs,
            p50=statistics.median(xs),p95=quantile(xs,.95)))
    return out


def fit(paths,validation_plan):
    groups=defaultdict(list);signatures={};hashes=[];kernels=None;hardware=None;benchmark=None
    for path in paths:
        rows=read(path);start=rows[0];assert start['args']['dataset']=='train'
        assert kernels is None or fingerprint(path)==kernels
        assert hardware is None or hardware_signature(path)==hardware
        current_benchmark=sha(path.parent/'bench/kimi_expanded_measure.py')
        assert benchmark is None or benchmark==current_benchmark
        benchmark=current_benchmark
        kernels=fingerprint(path);hardware=hardware_signature(path)
        context=runtime_signature(start)
        t=str(start['args']['threads']);assert t not in signatures or signatures[t]==context
        signatures[t]=context;hashes.append(dict(path=str(path),sha256=sha(path)))
        for p in points(rows):groups[p['family']].append(dict(p,source=str(path)))
    models={};cv={}
    for name,pp in groups.items():
        lengths=sorted({p['n'] for p in pp});shares=sorted({p['share'] for p in pp})
        if len(lengths)<3:raise ValueError(f'{name}: at least three measured lengths required')
        folds=[('n',n) for n in lengths[1:-1]]+[('share',s) for s in shares[1:-1]]
        candidates=[]
        for kind,ridge in [('surface',.01),('log_surface',.01)]+[(k,r) for k in ('geometry','hybrid_surface') for r in (.00001,.0001,.001,.01,.032,.1,1.)]:
            errors=[]
            try:
                for axis,value in folds:
                    train=[p for p in pp if p[axis]!=value];test=[p for p in pp if p[axis]==value]
                    m=fit_model(train,kind,ridge)
                    held_paths=defaultdict(list)
                    for p in test:held_paths[p['source'],p['workload'],p['config']['name']].append(p)
                    for rr in held_paths.values():
                        est=[prediction(m,p) for p in rr]
                        samples=[v for p in rr for v in p['samples']]
                        assert len({len(p['samples']) for p in rr})==1
                        totals=[sum(p['samples'][i] for p in rr) for i in range(len(rr[0]['samples']))]
                        e50=abs(statistics.median(v[0] for v in est)/statistics.median(samples)-1)
                        e95=abs(statistics.median(v[1] for v in est)/quantile(samples,.95)-1)
                        et=abs(sum(v[0] for v in est)/statistics.median(totals)-1)
                        fraction=sum(abs(v[0]/p['p50']-1)<=.15 for p,v in zip(rr,est))/len(rr)
                        errors.append(max(e50/.1,e95/.2,et/.1,.9/max(fraction,1e-9)))
                candidates.append((max(errors),kind,ridge))
            except (ValueError,ArithmeticError):continue
        if not candidates:raise ValueError(f'{name}: no valid training-only model')
        score,kind,ridge=min(candidates)
        models[name]=fit_model(pp,kind,ridge);cv[name]=dict(max_gate_ratio=score,kind=kind,ridge=ridge,objective="blocked per-path p50/p95/total/step gates")
    plan=json.loads(validation_plan.read_text())
    assert plan['workloads'] and plan['configs_by_threads']
    return dict(models=models,training=hashes,training_cv=cv,kernel_sha256=kernels,hardware=hardware,
                benchmark_sha256=benchmark,
                validation_plan=plan,validation_plan_sha256=sha(validation_plan),
                runtime_by_threads=signatures,source_sha256={n:sha(Path(n)) for n in SOURCES},
                status='frozen_candidate_requires_independent_validation')


def evaluate(paths,predictor):
    model=json.loads(predictor.read_text());assert model['source_sha256']=={n:sha(Path(n)) for n in SOURCES}
    summaries=[]
    for path in paths:
        rows=read(path);start=rows[0];assert start['args']['dataset']=='holdout'
        assert start['predictor_sha256']==sha(predictor)
        assert sha(path.parent/'bench/kimi_expanded_measure.py')==model['benchmark_sha256']
        assert start['args']['steps']==model['validation_plan']['steps']
        assert start['args']['repeats']==model['validation_plan']['repeats']
        assert fingerprint(path)==model['kernel_sha256'] and hardware_signature(path)==model['hardware']
        assert runtime_signature(start)==model['runtime_by_threads'][str(start['args']['threads'])]
        groups=defaultdict(list);totals=defaultdict(list)
        for r in rows:
            if r['event']=='trajectory':
                assert len(r['samples'])==model['validation_plan']['steps']
                totals[r['workload'],r['n'],r['config']['name']].append(r['total_ms'])
        for p in points(rows):
            p=dict(p,prediction=prediction(model['models'][p['family']],p))
            groups[p['workload'],p['n'],p['config']['name']].append(p)
        for (workload,n,name),pp in groups.items():
            assert len(totals[workload,n,name])==model['validation_plan']['repeats']
            xs=[x for p in pp for x in p['samples']];actual=statistics.median(xs);tail=quantile(xs,.95)
            pred=statistics.median(p['prediction'][0] for p in pp);pred_tail=statistics.median(p['prediction'][1] for p in pp)
            total=sum(p['prediction'][0] for p in pp);actual_total=statistics.median(totals[workload,n,name])
            result=dict(workload=workload,n=n,threads=pp[0]['threads'],config=pp[0]['config'],measured_p50=actual,predicted_p50=pred,
                measured_p95=tail,predicted_p95=pred_tail,p50_error=abs(pred/actual-1),p95_error=abs(pred_tail/tail-1),
                total_error=abs(total/actual_total-1),step_pass_fraction=sum(abs(p['prediction'][0]/p['p50']-1)<=.15 for p in pp)/len(pp))
            result['passed']=result['p50_error']<=.1 and result['p95_error']<=.2 and result['total_error']<=.1 and result['step_pass_fraction']>=.9
            summaries.append(result)
    # Compare all eligible backends, thread teams, shares and prefetch modes.
    plan=model['validation_plan']
    expected={(w,int(t),c['name']) for w in plan['workloads'] for t,cs in plan['configs_by_threads'].items() for c in cs}
    actual={(r['workload'],r['threads'],r['config']['name']) for r in summaries}
    assert len(summaries)==len(actual) and actual==expected,'incomplete or duplicate independent matrix'
    for r in summaries:
        assert r['n']==plan['workloads'][r['workload']]
        assert r['config'] in plan['configs_by_threads'][str(r['threads'])]
    groups=defaultdict(list)
    for r in summaries:groups[r['workload'],r['n'],r['config']['fraction']].append(r)
    decisions=[]
    for (workload,n,f),group in groups.items():
        chosen=min(group,key=lambda r:r['predicted_p50']);best=min(group,key=lambda r:r['measured_p50'])
        regret=chosen['measured_p50']/best['measured_p50']-1
        decisions.append(dict(workload=workload,n=n,fraction=f,chosen=dict(threads=chosen['threads'],config=chosen['config']),
            best=dict(threads=best['threads'],config=best['config']),regret=regret,passed=regret<=.05))
    assert summaries and decisions
    return dict(status='passed' if all(r['passed'] for r in summaries+decisions) else 'failed',
        predictor_sha256=sha(predictor),inputs=[dict(path=str(p),sha256=sha(p)) for p in paths],
        paths=summaries,decisions=decisions,scope='Only measured/independently validated backend, thread and prefetch families')


def simulate(path,predictor,configs=None,threads=None,validation=None):
    from bench.kimi_expanded_measure import validate_config
    model=json.loads(predictor.read_text());rows=read(path)
    assert model['source_sha256']=={n:sha(Path(n)) for n in SOURCES}
    assert fingerprint(path)==model['kernel_sha256'] and hardware_signature(path)==model['hardware']
    if configs is None:configs=model['validation_plan']['configs_by_threads']
    if isinstance(configs,dict):configs=configs.get('configs_by_threads',configs)
    if threads is None:
        if not isinstance(configs,dict):raise ValueError('thread list required for a shared configuration list')
        threads=sorted(map(int,configs))
    by_threads={t:configs[str(t)] if isinstance(configs,dict) else configs for t in threads}
    source_threads=str(rows[0]['args']['threads'])
    assert runtime_signature(rows[0])==model['runtime_by_threads'][source_threads]
    certified=False
    if validation:
        gate=json.loads(validation.read_text());assert gate['predictor_sha256']==sha(predictor)
        certified=gate['status']=='passed'
    results=[]
    for base in rows:
        if base['event']!='baseline_trace':continue
        n=base['n'];steps=sorted({r['step'] for r in base['selections']})
        if steps!=list(range(len(steps))) or not 1<=len(steps)<=32 or n+len(steps)>1048576:raise ValueError('unsupported decode trajectory')
        for t in threads:
            for c in by_threads[t]:
                if c['fraction']!=base['fraction']:continue
                validate_config(c,t);key=family(c,t)
                if key not in model['models']:raise ValueError('unmeasured backend/thread/prefetch family')
                estimates=[]
                for step in steps:
                    g=[block_geometry(r['blocks'],n+step+1,c['share'],tile=c['key_tile']) for r in base['selections'] if r['step']==step]
                    assert len(g)==7
                    point=dict(n=n,share=c['share'],fraction=c['fraction'],x=schedule_features(c,g,n+step+1,step))
                    estimates.append(prediction(model['models'][key],point))
                results.append(dict(workload=base['workload'],n=n,threads=t,config=c,p50_ms=statistics.median(x[0] for x in estimates),
                    p95_ms=statistics.median(x[1] for x in estimates),total_ms=sum(x[0] for x in estimates)))
    groups=defaultdict(list)
    for r in results:groups[r['workload'],r['n'],r['config']['fraction']].append(r)
    return dict(predictor_sha256=sha(predictor),predictions=results,recommendations_enabled=certified,
                choices=[min(g,key=lambda r:r['p50_ms']) for g in groups.values()] if certified else [],
                input_scope='baseline selection traces only; candidate timing records ignored')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['fit','evaluate','simulate'])
    p.add_argument('--input',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--predictor',type=Path);p.add_argument('--configs',type=Path)
    p.add_argument('--validation-plan',type=Path)
    p.add_argument('--threads',type=int,nargs='+');p.add_argument('--validation',type=Path);a=p.parse_args()
    result=(fit(a.input,a.validation_plan) if a.action=='fit' else evaluate(a.input,a.predictor) if a.action=='evaluate'
            else simulate(a.input[0],a.predictor,json.loads(a.configs.read_text()) if a.configs else None,a.threads,a.validation))
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')


if __name__=='__main__':main()
