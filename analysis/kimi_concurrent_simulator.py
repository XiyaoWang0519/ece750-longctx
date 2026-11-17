"""Frozen empirical simulator for the resident serial/concurrent split paths.

Supports fixed global shares, including unseen interpolation shares. It is not
a cycle-accurate model or an arbitrary DAG scheduler. Features come solely
from the GPU baseline trace. Training-only blocked CV selects a cost surface;
independent new workloads/shares evaluate the complete proposed decisions.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from analysis.kimi_sim_predict import block_geometry, quantile

KERNELS=['kvoffload/kimi_capacity.py','kvoffload/kimi_split.py','kvoffload/kimi_cpu_attention.py',
         'kvoffload/kimi_microbound.py','kvoffload/kimi_microbound_capacity.py']
THRESHOLDS=dict(p50=.10,p95=.20,step_median=.15,step_pass_fraction=.90,total=.10,regret=.05)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    assert rows[0]['event']=='started' and rows[-1]['event']=='complete'
    return rows


def fingerprint(path):return {p:digest(path.parent/p) for p in KERNELS}


def hardware_signature(path):
    result={}
    for filename,labels in [('gpu-before.txt',('Product Name','GPU UUID','Driver Version','CUDA Version')),
                            ('cpu.txt',('Model name','Thread(s) per core','Core(s) per socket','Socket(s)','On-line CPU(s) list'))]:
        for line in (path.parent/filename).read_text().splitlines():
            if ':' in line:
                label,value=line.strip().split(':',1)
                if label.strip() in labels:result[label.strip()]=value.strip()
    assert 'GPU UUID' in result and 'Model name' in result
    return result


def context(rows):
    start=rows[0]
    return dict({k:start[k] for k in ('torch_version','cuda','wait_policy','parallel_info')},
                profiler_in_clean_process=(start['args'].get('profile_after_workload',True)
                                           and start['args']['mode']!='refine'),
                initial_affinity_groups=[list(v) for v in sorted({tuple(v) for v in start['affinity'].values()})])


def feature(g,n,share):
    cpu=sum(x['cpu_tokens'] for x in g)/4096;gpu=sum(x['gpu_tokens'] for x in g)/4096
    return [1,n/4096,int(share>0),int(0<share<1),cpu,gpu,
            sum(x['cpu_runs'] for x in g)/7,sum(x['gpu_runs'] for x in g)/7,
            sum(x['cpu_tiles'] for x in g)/7,sum(x['gpu_tiles'] for x in g)/7,
            *[max(0,cpu-r*gpu) for r in (1/3,1,3)]]


def points(rows):
    diagnostics={(r['workload'],r['variant']):r for r in rows if r['event']=='diagnostic'}
    values=defaultdict(list)
    for r in rows:
        if r['event']=='trajectory':
            for step,t in enumerate(r['samples']):values[(r['workload'],r['variant'],step)].append(t['ms'])
    out=[]
    for (w,v,step),xs in values.items():
        f,s,e=v.split('/');fraction=float(f);share=float(s)
        own=diagnostics[(w,v)];base=diagnostics[(w,f+'/0.0/serial')]
        g=[block_geometry(r['blocks'],own['n']+step+1,share) for r in base['selections'] if r['step']==step]
        assert len(g)==7
        out.append(dict(workload=w,variant=v,step=step,n=own['n'],fraction=fraction,share=share,
                        execution=e,dataset=own['dataset'],x=feature(g,own['n']+step+1,share),
                        samples=xs,p50=statistics.median(xs),p95=quantile(xs,.95)))
    return out


def fit_model(pp,kind,ridge=.01):
    assert pp and all(p['dataset']=='train' for p in pp)
    model=dict(kind=kind,minimum_history=min(p['n'] for p in pp),maximum_history=max(p['n'] for p in pp))
    if kind=='geometry':
        x=np.array([p['x'] for p in pp]);model['ridge']=ridge
        for target in ('p50','p95'):
            y=np.array([p[target] for p in pp]);a=x/y[:,None]
            scale=np.maximum(np.linalg.norm(a,axis=0),1e-9);a=a/scale
            coef=np.linalg.solve(a.T@a+ridge*np.eye(x.shape[1]),a.T@np.ones(len(y)))/scale
            model[target]=coef.tolist()
    else:
        bins=defaultdict(list)
        for p in pp:bins[(p['n'],p['share'])].extend(p['samples'])
        model['knots']=[dict(n=n,share=s,p50=statistics.median(xs),p95=quantile(xs,.95))
                        for (n,s),xs in sorted(bins.items())]
        if kind=='hybrid_surface':
            model['geometry']=fit_model(pp,'geometry',ridge)
            for knot in model['knots']:
                group=[p for p in pp if p['n']==knot['n'] and p['share']==knot['share']]
                values=[prediction(model['geometry'],p) for p in group]
                for i,target in enumerate(('p50','p95')):
                    knot[target]-=statistics.median(v[i] for v in values)
    return model


def bracket(axis,value):
    axis=sorted(set(axis))
    if not axis[0]<=value<=axis[-1]:raise ValueError('outside interpolation envelope')
    if value in axis:return value,value,0.
    for a,b in zip(axis,axis[1:]):
        if a<value<b:return a,b,(value-a)/(b-a)
    raise ValueError('no interpolation bracket')


def prediction(model,p):
    if not model['minimum_history']<=p['n']<=model['maximum_history']:raise ValueError('history outside calibrated envelope')
    if not 0<=p['share']<=1 or p['fraction'] not in (.1,1.):raise ValueError('unsupported split or selector')
    if model['kind']=='geometry':
        values=[float(np.dot(p['x'],model[k])) for k in ('p50','p95')]
    else:
        knots=model['knots'];a,b,w=bracket([k['n'] for k in knots],p['n'])
        if a!=b and model['kind']=='log_surface':w=math.log(p['n']/a)/math.log(b/a)
        ends=[]
        for n in (a,b):
            rr=[k for k in knots if k['n']==n];c,d,u=bracket([k['share'] for k in rr],p['share'])
            lo=next(k for k in rr if k['share']==c);hi=next(k for k in rr if k['share']==d)
            ends.append([lo[k]*(1-u)+hi[k]*u for k in ('p50','p95')])
        values=[ends[0][i]*(1-w)+ends[1][i]*w for i in (0,1)]
        if model['kind']=='hybrid_surface':
            base=prediction(model['geometry'],p)
            values=[values[i]+base[i] for i in (0,1)]
    if min(values)<=0:raise ValueError('nonpositive prediction')
    return values[0],max(values)


def family(p):return f"{p['fraction']}/{p['execution']}"


def fit(path,additional_inputs=()):
    rows=read(path);pp=points(rows)
    assert not context(rows)['profiler_in_clean_process'],'profiler process is ineligible for clean calibration'
    extra=[]
    for other in additional_inputs:
        rr=read(other)
        assert fingerprint(other)==fingerprint(path),'cannot pool different kernels'
        assert context(rr)==context(rows),'cannot pool different runtimes'
        assert hardware_signature(other)==hardware_signature(path),'cannot pool different hardware'
        pp.extend(points(rr));extra.append(dict(path=str(other),sha256=digest(other)))
    assert all(p['dataset']=='train' for p in pp)
    assert not any(r['event']=='trajectory' and r['dataset']=='holdout' for r in rows)
    models={};selection={}
    for f in sorted({family(p) for p in pp}):
        data=[p for p in pp if family(p)==f];candidates=[]
        folds=[('n',n) for n in sorted({p['n'] for p in data})[1:-1]]
        folds += [('share',s) for s in sorted({p['share'] for p in data})[1:-1]]
        for kind,ridge in ([('surface',0),('log_surface',0)]+[('geometry',r) for r in (.001,.01,.1,1.)]
                           +[('hybrid_surface',r) for r in (.001,.01,.1)]):
            errors=[];details=[]
            for axis,value in folds:
                train=[p for p in data if p[axis]!=value];test=[p for p in data if p[axis]==value]
                m=fit_model(train,kind,ridge)
                byvariant=defaultdict(list)
                for p in test:byvariant[(p['workload'],p['variant'])].append(p)
                fold_errors=[]
                for group in byvariant.values():
                    ys=[prediction(m,p) for p in group];xs=[s for p in group for s in p['samples']]
                    e50=abs(statistics.median(y[0] for y in ys)/statistics.median(xs)-1)
                    e95=abs(statistics.median(y[1] for y in ys)/quantile(xs,.95)-1)
                    fold_errors.append(max(e50,e95/2))
                errors.extend(fold_errors);details.append(dict(axis=axis,value=value,max_normalized_error=max(fold_errors)))
            score=max(errors)+.5*statistics.median(errors)
            candidates.append(dict(kind=kind,ridge=ridge,score=score,folds=details))
        winner=min(candidates,key=lambda c:c['score'])
        models[f]=fit_model(data,winner['kind'],winner['ridge']);selection[f]=candidates
    return dict(schema_version=1,status='frozen_unvalidated',models=models,training_only_selection=selection,
                additional_training_inputs=extra,
                training_sha256=digest(path),kernel_sha256=fingerprint(path),runtime=context(rows),thresholds=THRESHOLDS,
                simulator_source_sha256=digest(Path(__file__)),
                hardware=hardware_signature(path),
                domain=dict(hardware='ece-nebula20 PRO9945WX / RTX PRO6000 Blackwell Max-Q',
                            model_revision='e1df551a447157d4658b573f9a695d57658590e9',batch=1,dtype='BF16',
                            history=[4096,131072],fractions=[.1,1.],cpu_share=[0,1],
                            maximum_validated_decode_steps=32,
                            execution=['serial','concurrent'],main_cores=[0,1,2,3],worker_cores=[6,7,8,9],
                            threads_per_team=4,wait_policy='PASSIVE',key_tile=4096),
                scope='empirical resident-path fixed-share simulation; no arbitrary DAG, prefetch, other kernels or 1M')


def evaluate(path,predictor):
    frozen=json.loads(predictor.read_text());rows=read(path)
    assert frozen['simulator_source_sha256']==digest(Path(__file__)),'simulator implementation changed after freeze'
    assert rows[0]['predictor_sha256']==digest(predictor),'predictor was not sealed before evaluation'
    assert frozen['kernel_sha256']==fingerprint(path),'kernel mismatch'
    assert frozen['runtime']==context(rows),'runtime mismatch'
    assert frozen['hardware']==hardware_signature(path),'hardware/driver mismatch'
    pp=points(rows);assert all(p['dataset']=='holdout' for p in pp)
    byvariant=defaultdict(list);predictions=[]
    for p in pp:
        a,b=prediction(frozen['models'][family(p)],p)
        r=dict(p,predicted_p50=a,predicted_p95=b,p50_error=abs(a/p['p50']-1))
        byvariant[(p['workload'],p['variant'])].append(r);predictions.append(r)
    totals=defaultdict(list)
    for r in rows:
        if r['event']=='trajectory':totals[(r['workload'],r['variant'])].append(r['total_ms'])
    summaries=[]
    for (w,v),group in byvariant.items():
        xs=[s for p in group for s in p['samples']];a=statistics.median(p['predicted_p50'] for p in group)
        b=statistics.median(p['predicted_p95'] for p in group);m=statistics.median(xs);q=quantile(xs,.95)
        total=sum(p['predicted_p50'] for p in group);actual_total=statistics.median(totals[(w,v)])
        r=dict(workload=w,variant=v,n=group[0]['n'],fraction=group[0]['fraction'],share=group[0]['share'],execution=group[0]['execution'],
               measured_p50=m,measured_p95=q,predicted_p50=a,predicted_p95=b,p50_error=abs(a/m-1),p95_error=abs(b/q-1),
               step_pass_fraction=sum(p['p50_error']<=.15 for p in group)/len(group),
               predicted_total=total,measured_total=actual_total,total_error=abs(total/actual_total-1))
        r['pass_']=r['p50_error']<=.10 and r['p95_error']<=.20 and r['step_pass_fraction']>=.9 and r['total_error']<=.10
        summaries.append(r)
    ranks=defaultdict(list)
    for r in summaries:
        ranks[(r['workload'],r['fraction'],r['execution'])].append(r)
        ranks[(r['workload'],r['fraction'],'joint')].append(r)
    ranking=[]
    for (w,f,e),group in ranks.items():
        chosen=min(group,key=lambda r:r['predicted_p50']);best=min(group,key=lambda r:r['measured_p50'])
        regret=chosen['measured_p50']/best['measured_p50']-1
        ranking.append(dict(workload=w,fraction=f,execution=e,chosen=chosen['variant'],best=best['variant'],regret=regret,pass_=regret<=.05))
    passed=all(r['pass_'] for r in summaries+ranking)
    return dict(status='passed_independent_validation' if passed else 'failed_validation',
                predictor_sha256=digest(predictor),input_sha256=digest(path),thresholds=THRESHOLDS,
                summaries=summaries,ranking=ranking,predictions=predictions,
                fresh_shares=[.125,.375,.625,.875],fresh_lengths=sorted({p['n'] for p in pp}),
                max_p50_error=max(r['p50_error'] for r in summaries),max_p95_error=max(r['p95_error'] for r in summaries),
                max_total_error=max(r['total_error'] for r in summaries),max_regret=max(r['regret'] for r in ranking))


def simulate(path,predictor,shares,validation=None):
    """Counterfactual schedules without consuming any candidate latency rows."""
    frozen=json.loads(predictor.read_text());rows=read(path)
    assert frozen['simulator_source_sha256']==digest(Path(__file__)),'simulator implementation changed after freeze'
    assert frozen['kernel_sha256']==fingerprint(path),'kernel mismatch'
    assert frozen['runtime']==context(rows),'runtime mismatch'
    assert frozen['hardware']==hardware_signature(path),'hardware/driver mismatch'
    certified=False
    if validation is not None:
        gate=json.loads(validation.read_text())
        assert gate['predictor_sha256']==digest(predictor),'validation belongs to a different predictor'
        certified=gate['status']=='passed_independent_validation'
    results=[]
    for base in rows:
        if base['event']!='diagnostic' or not base['variant'].endswith('/0.0/serial'):continue
        fraction=float(base['variant'].split('/')[0]);steps=sorted({r['step'] for r in base['selections']})
        if steps!=list(range(len(steps))) or not 1<=len(steps)<=32:
            raise ValueError('baseline must contain 1–32 contiguous decode steps')
        for execution in ('serial','concurrent'):
            for share in shares:
                values=[]
                for step in steps:
                    g=[block_geometry(r['blocks'],base['n']+step+1,share) for r in base['selections'] if r['step']==step]
                    assert len(g)==7
                    p=dict(n=base['n'],fraction=fraction,share=share,execution=execution,
                           x=feature(g,base['n']+step+1,share))
                    values.append(prediction(frozen['models'][family(p)],p))
                results.append(dict(workload=base['workload'],fraction=fraction,share=share,execution=execution,
                                    p50_ms=statistics.median(v[0] for v in values),
                                    p95_ms=statistics.median(v[1] for v in values),
                                    trajectory_ms=sum(v[0] for v in values),steps=len(steps)))
    groups=defaultdict(list)
    for r in results:groups[(r['workload'],r['fraction'])].append(r)
    choices=[min(rr,key=lambda r:r['p50_ms']) for rr in groups.values()] if certified else []
    return dict(predictor_sha256=digest(predictor),recommendations_enabled=certified,predictions=results,
                chosen=choices,input_scope='only share0 serial baseline block trace; all candidate latency rows ignored')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['fit','evaluate','simulate'])
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--predictor',type=Path)
    p.add_argument('--validation',type=Path)
    p.add_argument('--additional-input',type=Path,action='append',default=[])
    p.add_argument('--shares',type=float,nargs='+',default=[0,.125,.25,.375,.5,.625,.75,.875,1.])
    a=p.parse_args()
    result=(fit(a.input,a.additional_input) if a.action=='fit' else evaluate(a.input,a.predictor) if a.action=='evaluate'
            else simulate(a.input,a.predictor,a.shares,a.validation))
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')


if __name__=='__main__':main()
