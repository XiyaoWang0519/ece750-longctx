"""Falsifiable geometry cost predictor: fit training only, freeze, then evaluate.

This is an adequacy probe for a future simulator, not a hardware-equivalent
simulator. Positive costs are fitted to clean wall timing, never profiler sums.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np

FEATURES=['fixed','cpu_active','mixed','cpu_runs','gpu_runs','cpu_tiles','gpu_tiles','cpu_ktokens','gpu_ktokens']


def fingerprint(path):
    # Bind numerical kernels and dispatch, not merely a machine nickname.
    files=['kvoffload/kimi_capacity.py','kvoffload/kimi_cpu_attention.py','kvoffload/kimi_split.py',
           'kvoffload/kimi_microbound.py','kvoffload/kimi_microbound_capacity.py']
    return {name:hashlib.sha256((path.parent/name).read_bytes()).hexdigest() for name in files}


def context_signature(start,kind):
    if kind=='model':return {'execution':'serial_model_trajectories','threads':4}
    return dict(wait_policy=start.get('wait_policy','default'),gil_interval=start.get('gil_interval',.005),
                measurement_order=start['args'].get('order','interleaved'),threads=4,
                isolated_pools=start['args'].get('isolate_pools',False))


def read(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]['event']=='started' and rows[-1]['event']=='complete',f'incomplete {path}'
    return rows


def quantile(xs,p):
    xs=sorted(xs);i=(len(xs)-1)*p
    return xs[int(i)]+(xs[math.ceil(i)]-xs[int(i)])*(i-int(i))


def features(geometries):
    return [1.,sum(g['cpu_tokens']>0 for g in geometries),sum(g['mixed'] for g in geometries),
            sum(g['cpu_runs'] for g in geometries),sum(g['gpu_runs'] for g in geometries),
            sum(g['cpu_tiles'] for g in geometries),sum(g['gpu_tiles'] for g in geometries),
            sum(g['cpu_tokens'] for g in geometries)/4096,sum(g['gpu_tokens'] for g in geometries)/4096]


def block_geometry(blocks,length,share,block=128,tile=4096):
    runs=[]
    for b in sorted(set(blocks)):
        start,end=b*block,min((b+1)*block,length)
        assert 0<=start<end<=length
        if runs and runs[-1][1]==start:runs[-1][1]=end
        else:runs.append([start,end])
    total=sum(b-a for a,b in runs);cut=int(total*share);offset=0
    parts={'cpu':[],'gpu':[]}
    for a,b in runs:
        size=b-a;take=min(size,max(0,cut-offset));offset+=size
        if take:parts['cpu'].append(take)
        if size>take:parts['gpu'].append(size-take)
    result=dict(selected=total,mixed=int(0<cut<total))
    for device,sizes in parts.items():
        result.update({device+'_tokens':sum(sizes),device+'_runs':len(sizes),
                       device+'_tiles':sum((n+tile-1)//tile for n in sizes)})
    return result


def model_points(rows,baseline_geometry=False):
    diagnostic={(r['workload'],r['variant']):r for r in rows if r['event']=='diagnostic'}
    timings=defaultdict(list)
    for r in rows:
        if r['event']=='trajectory':
            for step,s in enumerate(r['samples']):timings[(r['workload'],r['variant'],step)].append(s['ms'])
    points=[]
    for (w,v,step),xs in timings.items():
        d=diagnostic[(w,v)]
        if baseline_geometry:
            fraction,share=v.split('/');baseline=diagnostic[(w,fraction+'/0.0')]
            g=[block_geometry(s['blocks'],d['n']+step+1,float(share)) for s in baseline['selections'] if s['step']==step]
        else:g=[s['geometry'] for s in d['selections'] if s['step']==step]
        assert len(g)==7
        points.append(dict(workload=w,variant=v,step=step,dataset=d['dataset'],n=d['n'],
                           x=features(g)+[(d['n']+step+1)*len(g)/4096],
                           x_names=FEATURES+['history_ktokens'],samples=xs,p50=statistics.median(xs),p95=quantile(xs,.95)))
    return points


def replay_points(rows):
    points=[]
    for r in rows:
        if r['event']!='case':continue
        for variant,xs in r['samples'].items():
            op,share=variant.split('/')
            geometry=dict(r['geometries'][share])
            if op.startswith('packed') and r.get('packed_geometry')=='gathered_contiguous':
                for device in ('cpu','gpu'):
                    count=geometry[device+'_tokens'];geometry[device+'_runs']=int(count>0)
                    geometry[device+'_tiles']=(count+4095)//4096
            points.append(dict(artifact=r['artifact'],workload=r['workload'],variant=variant,dataset=r['dataset'],
                               operation=op,n=r['n'],selected_tokens=geometry['selected'],fraction=r['fraction'],x=features([geometry]),
                               samples=[x['ms'] for x in xs],p50=statistics.median(x['ms'] for x in xs),
                               p95=quantile([x['ms'] for x in xs],.95)))
    return points


def fit_positive(points, relative=False):
    assert points and all(p['dataset']=='train' for p in points)
    x=np.array([p['x'] for p in points],dtype=float);y=np.array([p['p50'] for p in points])
    if relative:x=x/y[:,None];y=np.ones_like(y)
    scale=np.maximum(np.linalg.norm(x,axis=0),1);a=x/scale
    # Deterministic nonnegative ridge coordinate descent; small ridge resolves
    # correlated run/tile terms without hiding negative physical costs.
    coef=np.zeros(x.shape[1]);ridge=1e-4
    for _ in range(20000):
        old=coef.copy()
        for j in range(len(coef)):
            residual=y-a@coef+a[:,j]*coef[j]
            coef[j]=max(0.,np.dot(a[:,j],residual)/(np.dot(a[:,j],a[:,j])+ridge))
        if np.max(np.abs(coef-old))<1e-9:break
    coef=coef/scale
    original_x=np.array([p['x'] for p in points],dtype=float);original_y=np.array([p['p50'] for p in points])
    pred=original_x@coef
    ratios=[t/max(p,1e-9) for p,row in zip(pred,points) for t in row['samples']]
    return dict(features=points[0].get('x_names',FEATURES),coefficients=coef.tolist(),p95_multiplier=quantile(ratios,.95),
                train_points=len(points),training_median_error=statistics.median(abs(pred-original_y)/original_y),
                training_max_error=float(max(abs(pred-original_y)/original_y)),
                minimum_history=min(p['n'] for p in points),maximum_history=max(p['n'] for p in points),
                fit='nonnegative ridge geometry regression; no holdout timings consumed',relative_objective=relative)


def predict(model,p):
    if model.get('fit')=='selected_token_interpolation':
        points=model['points'];n=p['selected_tokens']
        if n<points[0]['tokens'] or n>points[-1]['tokens']:raise ValueError('selected token count outside calibrated range')
        for row in points:
            if n==row['tokens']:return row['p50'],row['p95']
        for a,b in zip(points,points[1:]):
            if a['tokens']<n<b['tokens']:
                w=(n-a['tokens'])/(b['tokens']-a['tokens'])
                return tuple(a[k]*(1-w)+b[k]*w for k in ('p50','p95'))
        raise ValueError('no interpolation bracket')
    # A bounded trace predictor: values outside the length envelope rejected.
    if not model['minimum_history']<=p['n']<=model['maximum_history']:
        raise ValueError('history outside calibrated range')
    named=dict(zip(p.get('x_names',FEATURES),p['x']))
    value=sum(a*named[name] for name,a in zip(model['features'],model['coefficients']))
    upper=(sum(a*named[name] for name,a in zip(model['features'],model['p95_coefficients']))
           if 'p95_coefficients' in model else value*model['p95_multiplier'])
    return value,max(value,upper)


def fit(args):
    rows=read(args.input)
    points=model_points(rows,args.baseline_geometry) if args.kind=='model' else replay_points(rows)
    additional=[]
    for path in args.additional_input:
        rr=read(path)
        assert fingerprint(path)==fingerprint(args.input),'Cannot pool different kernels'
        assert context_signature(rr[0],args.kind)==context_signature(rows[0],args.kind),'Cannot pool different execution contexts'
        points.extend(model_points(rr,args.baseline_geometry) if args.kind=='model' else replay_points(rr))
        additional.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert all(p['dataset']=='train' for p in points),'Holdout timing must not enter fit input'
    groups={'model':points} if args.kind=='model' else {op:[p for p in points if p['operation']==op] for op in ('adapter','packed_serial','packed_concurrent')}
    if args.kind=='replay' and args.stratify_share:
        groups={v:[p for p in points if p['variant']==v] for v in sorted({p['variant'] for p in points})}
    models={k:fit_positive(v,args.relative_fit) for k,v in groups.items()}
    if args.quantile_fit:
        for k,v in groups.items():
            q=fit_positive([dict(p,p50=p['p95']) for p in v],args.relative_fit)
            models[k]['p95_coefficients']=q['coefficients']
    if args.packed_interpolation:
        assert args.kind=='replay'
        for op in ('packed_serial','packed_concurrent'):
            for key in list(models):
                if key.startswith(op):del models[key]
            for variant,fraction in sorted({(p['variant'],p['fraction']) for p in points if p['operation']==op}):
                bins=defaultdict(list)
                for p in points:
                    if p['variant']==variant and p['fraction']==fraction:bins[p['selected_tokens']].append(p)
                knots=[dict(tokens=n,p50=statistics.median(p['p50'] for p in pp),
                            p95=statistics.median(p['p95'] for p in pp),cases=len(pp)) for n,pp in sorted(bins.items())]
                models[f'{variant}/f{fraction}']=dict(fit='selected_token_interpolation',points=knots,
                    scope='complete packed path, fixed share/fraction/runtime; real training tensors and derived training prefixes')
    return dict(kind=args.kind,models=models,
                baseline_geometry=args.baseline_geometry,
                execution_context=context_signature(rows[0],args.kind),
                source_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                additional_inputs=additional,
                kernel_sha256=fingerprint(args.input),
                thresholds=dict(p50=.10,p95=.20,step_median=.15,step_pass_fraction=.90,regret=.05,total_p50=.10),
                domain=dict(host='ece-nebula20',model_revision='e1df551',batch=1,intraop_threads=4,
                            dtype='BF16 storage / FP32 MLA compute',backend='split',prefill='reference',
                            software='frozen archive; reference short convolution',cpu_shares=[0,.25,1],fractions=[.1,1.]),
                status='frozen_unvalidated_no_recommendations')


def evaluate(args):
    frozen=json.loads(args.predictor.read_text());rows=read(args.input)
    if 'kernel_sha256' in frozen:
        assert fingerprint(args.input)==frozen['kernel_sha256'],'Kernel/dispatch changed; recalibration required'
    if 'execution_context' in frozen:
        expected=dict(frozen['execution_context'])
        if frozen['kind']=='replay':expected.setdefault('isolated_pools',False)
        assert context_signature(rows[0],frozen['kind'])==expected,'Runtime/order context changed; prediction rejected'
    baseline=args.baseline_geometry or frozen.get('baseline_geometry',False)
    points=model_points(rows,baseline) if frozen['kind']=='model' else replay_points(rows)
    predictions=[]
    for p in points:
        key='model' if frozen['kind']=='model' else p['variant'] if p['variant'] in frozen['models'] else p['operation']
        interpolated=f"{p['variant']}/f{p.get('fraction')}"
        if interpolated in frozen['models']:key=interpolated
        try:a,b=predict(frozen['models'][key],p)
        except ValueError as e:
            predictions.append(dict(**p,rejected=str(e)));continue
        predictions.append(dict(**p,predicted_p50=a,predicted_p95=b,
                                p50_error=abs(a-p['p50'])/p['p50'],p95_error=abs(b-p['p95'])/p['p95']))
    # Pooled token distribution, evaluated separately for every workload/path.
    groups=defaultdict(list)
    for p in predictions:groups[(p['workload'],p['variant'],p.get('fraction'))].append(p)
    summaries=[]
    for (w,v,fraction),pp in groups.items():
        if any('rejected' in p for p in pp):continue
        xs=[t for p in pp for t in p['samples']];a=statistics.median(p['predicted_p50'] for p in pp)
        b=statistics.median(p['predicted_p95'] for p in pp);m=statistics.median(xs);q=quantile(xs,.95)
        if frozen['kind']=='replay':
            # Different layer tensors are separate cases, not one latency distribution.
            m=statistics.median(p['p50'] for p in pp);q=statistics.median(p['p95'] for p in pp)
        summaries.append(dict(workload=w,variant=v,fraction=fraction,dataset=pp[0]['dataset'],measured_p50=m,measured_p95=q,
                              predicted_p50=a,predicted_p95=b,p50_error=abs(a-m)/m,p95_error=abs(b-q)/q,
                              step_pass_fraction=sum(p['p50_error']<=.15 for p in pp)/len(pp)))
    totals=[]
    if frozen['kind']=='model':
        bykey={(p['workload'],p['variant'],p['step']):p for p in predictions if 'rejected' not in p}
        total_groups=defaultdict(list)
        for r in rows:
            if r['event']=='trajectory':total_groups[(r['workload'],r['variant'])].append(r)
        for (w,v),rr in total_groups.items():
            if (w,v,0) not in bykey:continue
            predicted=sum(bykey[(w,v,i)]['predicted_p50'] for i in range(len(rr[0]['samples'])))
            measured=statistics.median(r['total_ms'] for r in rr)
            totals.append(dict(workload=w,variant=v,dataset=rr[0]['dataset'],predicted_ms=predicted,
                               measured_ms=measured,relative_error=abs(predicted-measured)/measured))
    ranks=defaultdict(list)
    if frozen['kind']=='model':
        for r in summaries:
            family=r['variant'].rsplit('/',1)[0];ranks[(r['workload'],family)].append(r)
    else:
        for p in predictions:
            if 'rejected' in p:continue
            ranks[(p['artifact'],p['operation'])].append(dict(p,measured_p50=p['p50']))
    ranking=[]
    for (w,family),rr in ranks.items():
        chosen=min(rr,key=lambda r:r['predicted_p50']);best=min(rr,key=lambda r:r['measured_p50'])
        ranking.append(dict(workload=w,family=family,dataset=rr[0]['dataset'],chosen=chosen['variant'],
                            best=best['variant'],regret=chosen['measured_p50']/best['measured_p50']-1))
    hold=[r for r in summaries if r['dataset']=='holdout'];th=frozen['thresholds']
    point_gate=all(p['p50_error']<=th['p50'] and p['p95_error']<=th['p95'] for p in predictions
                   if p['dataset']=='holdout' and 'rejected' not in p) if frozen['kind']=='replay' else True
    passed=bool(hold) and not any('rejected' in p for p in predictions if p['dataset']=='holdout') and point_gate
    passed &= all(r['p50_error']<=th['p50'] and r['p95_error']<=th['p95'] and r['step_pass_fraction']>=th['step_pass_fraction'] for r in hold)
    passed &= all(r['regret']<=th['regret'] for r in ranking if r['dataset']=='holdout')
    passed &= all(r['relative_error']<=th['total_p50'] for r in totals if r['dataset']=='holdout')
    operation_gates={}
    for op in ('model',) if frozen['kind']=='model' else sorted({p['operation'] for p in predictions}):
        pp=[p for p in predictions if p['dataset']=='holdout' and (op=='model' or p['operation']==op)]
        ss=[r for r in hold if op=='model' or r['variant'].startswith(op+'/')]
        rr=[r for r in ranking if r['dataset']=='holdout' and (op=='model' or r['family']==op)]
        okay=bool(pp) and not any('rejected' in p for p in pp)
        okay &= all(r['p50_error']<=th['p50'] and r['p95_error']<=th['p95'] and
                    r['step_pass_fraction']>=th['step_pass_fraction'] for r in ss)
        if frozen['kind']=='replay':
            okay &= all(p['p50_error']<=th['p50'] and p['p95_error']<=th['p95'] for p in pp if 'rejected' not in p)
        okay &= all(r['regret']<=th['regret'] for r in rr)
        okay &= all(r['relative_error']<=th['total_p50'] for r in totals if r['dataset']=='holdout')
        operation_gates[op]=dict(pass_=okay,eligible_for_prediction=okay,holdout_points=len(pp))
    variant_gates={}
    if frozen['kind']=='replay':
        for variant in sorted({p['variant'] for p in predictions}):
            pp=[p for p in predictions if p['dataset']=='holdout' and p['variant']==variant]
            okay=bool(pp) and all('rejected' not in p and p['p50_error']<=th['p50'] and p['p95_error']<=th['p95'] for p in pp)
            variant_gates[variant]=dict(pass_=okay,holdout_points=len(pp),
                max_p50_error=max((p['p50_error'] for p in pp if 'rejected' not in p),default=None),
                max_p95_error=max((p['p95_error'] for p in pp if 'rejected' not in p),default=None))
    return dict(status='passed_scoped_validation' if passed else 'failed_validation',operation_gates=operation_gates,
                variant_gates=variant_gates,
                geometry_source='GPU-baseline trace, repartitioned counterfactually' if baseline else 'measured variant trace',
                predictor_sha256=hashlib.sha256(args.predictor.read_bytes()).hexdigest(),thresholds=th,
                summaries=summaries,totals=totals,ranking=ranking,predictions=predictions,
                scope='observed workload/kernel/domain only; no proof of rare tails,1M,other hardware or unseen concurrency')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['fit','evaluate'])
    p.add_argument('--kind',choices=['model','replay'],default='model');p.add_argument('--input',type=Path,required=True)
    p.add_argument('--predictor',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--relative-fit',action='store_true');p.add_argument('--quantile-fit',action='store_true')
    p.add_argument('--baseline-geometry',action='store_true')
    p.add_argument('--additional-input',type=Path,action='append',default=[])
    p.add_argument('--stratify-share',action='store_true')
    p.add_argument('--packed-interpolation',action='store_true')
    a=p.parse_args();result=fit(a) if a.action=='fit' else evaluate(a)
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')

if __name__=='__main__':main()
