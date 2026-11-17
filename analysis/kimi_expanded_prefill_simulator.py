"""Separate prefill cost model; decode and prefill are never pooled."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analysis.kimi_concurrent_simulator import fit_model,prediction as base_prediction,hardware_signature
from analysis.kimi_expanded_simulator import fingerprint,runtime_signature
from analysis.kimi_sim_predict import read,quantile

SOURCES=['analysis/kimi_expanded_prefill_simulator.py','analysis/kimi_concurrent_simulator.py',
         'analysis/kimi_expanded_simulator.py','analysis/kimi_sim_predict.py']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def point(n,q,samples=None,dataset='train',capacity=None):
    capacity=n+q if capacity is None else capacity
    if not n+q<=capacity<=1048576:raise ValueError('invalid reserved capacity')
    if n<0 or not 32<=q<=512 or n+q>1048576:raise ValueError('outside calibrated prefill shape domain')
    a=n/1048576;b=q/512;tiles=math.ceil(q/256)
    p=dict(n=n,share=b,fraction=1.,query_tokens=q,dataset=dataset,
           x=[1,a,b,a*b,b*b,tiles,a*tiles,math.log2(q),int(n==0),capacity/1048576*int(n==0),math.ceil((n+q)/4096)*b/256])
    if samples is not None:p.update(samples=samples,p50=statistics.median(samples),p95=quantile(samples,.95))
    return p


def prefill_features(p,spec):
    if spec is None:return p
    n=p['n'];q=p['query_tokens']/512;t=math.ceil(p['query_tokens']/128)
    c=n/(n+spec['scale']) if spec['mode']=='saturate' else 1-math.exp(-n/spec['scale'])
    return dict(p,x=p['x']+[t,n/1048576*t,c,c*q,c*q*q])


def prediction(model,p):
    return base_prediction(model,prefill_features(p,model.get('prefill_feature_spec')))


def upload_point(n,capacity,payload,samples=None):
    if not 0<n<=capacity<=1048576 or payload<=0:raise ValueError('invalid index upload geometry')
    p=dict(n=n,share=0.,fraction=1.,dataset='train',capacity=capacity,payload_bytes=payload,
           x=[1,payload/1073741824])
    if samples is not None:p.update(samples=samples,p50=statistics.median(samples),p95=quantile(samples,.95))
    return p


def upload_points(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['event']=='index_upload_sample':
            groups[r['workload'],r['n'],r['capacity'],r['payload_bytes']].append(r['timing']['ms'])
    return [dict(upload_point(n,c,b,xs),workload=w) for (w,n,c,b),xs in groups.items()]


def upload_features(point,hinge_bytes,cache_spec=None):
    x=list(point['x'])
    if cache_spec is not None:
        b=point['payload_bytes']/2**20
        first,second,width=cache_spec['first'],cache_spec['second'],cache_spec['width']
        x.extend([max(0,b-first)/1024,max(0,b-second)/1024,1/(1+math.exp(-(b-second)/width))])
    elif hinge_bytes is not None:x.append(max(0.,(point['payload_bytes']-hinge_bytes)/1073741824))
    return dict(point,x=x)


def predict_upload(model,point):
    return prediction(model,upload_features(point,model.get('payload_hinge_bytes'),model.get('upload_cache_spec')))


def fit_upload(pp):
    lengths=sorted({p['n'] for p in pp})
    if len(lengths)<3:raise ValueError('index upload needs at least three training lengths')
    candidates=[]
    # Exactness checks/conversion can cross a CPU-cache working-set boundary.
    # Select both the slope transition and ridge using training-only folds.
    specs=[(h,None) for h in (None,32*2**20,64*2**20,128*2**20)]
    specs += [(None,dict(first=f,second=s,width=w)) for f in (32,64,96) for s in (160,192,224) for w in (8,16,32,64)]
    for hinge,cache_spec in specs:
        transformed=[upload_features(p,hinge,cache_spec) for p in pp]
        for ridge in (.000001,.00001,.0001,.001,.01):
            errors=[]
            try:
                for n in lengths[1:-1]:
                    m=fit_model([p for p in transformed if p['n']!=n],'geometry',ridge)
                    for p in transformed:
                        if p['n']==n:
                            a,b=prediction(m,p);errors.append(max(abs(a/p['p50']-1),abs(b/p['p95']-1)/2))
                candidates.append(dict(max_normalized_error=max(errors),ridge=ridge,payload_hinge_bytes=hinge,upload_cache_spec=cache_spec))
            except (ValueError,ArithmeticError):continue
    if not candidates:raise ValueError('no valid index upload model')
    best=min(candidates,key=lambda c:c['max_normalized_error'])
    model=fit_model([upload_features(p,best['payload_hinge_bytes'],best['upload_cache_spec']) for p in pp],'geometry',best['ridge'])
    model['payload_hinge_bytes']=best['payload_hinge_bytes']
    model['upload_cache_spec']=best['upload_cache_spec']
    return model,dict(best,candidates=candidates)


def fit(paths,planpath):
    uploads=[];groups=defaultdict(list);runtime=None;kernels=None;hardware=None;benchmark=None
    for path in paths:
        rows=read(path);start=rows[0];assert start['args']['dataset']=='train'
        uploads.extend(upload_points(rows))
        signature=runtime_signature(start)
        assert runtime is None or signature==runtime;runtime=signature
        assert kernels is None or fingerprint(path)==kernels;kernels=fingerprint(path)
        assert hardware is None or hardware_signature(path)==hardware;hardware=hardware_signature(path)
        value=sha(path.parent/'bench/kimi_expanded_prefill.py')
        assert benchmark is None or value==benchmark;benchmark=value
        cases=defaultdict(list)
        for r in rows:
            if r['event']=='prefill_sample':cases[r['backend'],r['n'],r['query_tokens'],r['capacity']].append(r['timing']['ms'])
        for (backend,n,q,c),xs in cases.items():groups[backend].append(point(n,q,xs,capacity=c))
    models={};cv={}
    for backend,pp in groups.items():
        lengths=sorted({p['n'] for p in pp});queries=sorted({p['query_tokens'] for p in pp})
        assert len(lengths)>=3 and len(queries)>=3
        folds=[('n',n) for n in lengths[1:-1]]+[('query_tokens',q) for q in queries[1:-1]]
        choices=[]
        specs=[None]+[dict(scale=s,mode=m) for s in (4096,16384,65536) for m in ('saturate','exponential')]
        for spec in specs:
            for kind,ridge in [('surface',.01)]+[(k,r) for k in ('geometry','hybrid_surface') for r in (.00001,.0001,.001,.01,.1)]:
                errors=[]
                try:
                    for axis,value in folds:
                        train=[prefill_features(p,spec) for p in pp if p[axis]!=value]
                        m=fit_model(train,kind,ridge);m['prefill_feature_spec']=spec
                        for p in pp:
                            if p[axis]==value:
                                a,b=prediction(m,p);errors.append(max(abs(a/p['p50']-1),abs(b/p['p95']-1)/2))
                    choices.append(dict(max_normalized_error=max(errors),kind=kind,ridge=ridge,prefill_feature_spec=spec))
                except (ValueError,ArithmeticError):continue
        if not choices:raise ValueError('no viable prefill model')
        best=min(choices,key=lambda r:r['max_normalized_error'])
        models[backend]=fit_model([prefill_features(p,best['prefill_feature_spec']) for p in pp],best['kind'],best['ridge'])
        models[backend]['prefill_feature_spec']=best['prefill_feature_spec'];cv[backend]=best
    upload_model,upload_cv=fit_upload(uploads)
    return dict(index_upload_model=upload_model,index_upload_cv=upload_cv,status='frozen_prefill_candidate',models=models,training_cv=cv,runtime=runtime,
        hardware=hardware,kernel_sha256=kernels,benchmark_sha256=benchmark,
        source_sha256={n:sha(Path(n)) for n in SOURCES},validation_plan=json.loads(planpath.read_text()),
        training=[dict(path=str(p),sha256=sha(p)) for p in paths],validation_plan_sha256=sha(planpath),
        scope='resident whole-model prefill with incremental CPU index building; GPU index upload, loading, restore and answer quality are separate')


def evaluate(paths,predictor):
    frozen=json.loads(predictor.read_text());assert frozen['source_sha256']=={n:sha(Path(n)) for n in SOURCES}
    out=[];upload_out=[]
    for path in paths:
        rows=read(path);start=rows[0]
        assert start['args']['dataset']=='holdout' and start['predictor_sha256']==sha(predictor)
        assert fingerprint(path)==frozen['kernel_sha256'] and hardware_signature(path)==frozen['hardware']
        assert sha(path.parent/'bench/kimi_expanded_prefill.py')==frozen['benchmark_sha256']
        assert runtime_signature(start)==frozen['runtime']
        for p in upload_points(rows):
            assert len(p['samples'])==frozen['validation_plan']['repeats']
            a,b=predict_upload(frozen['index_upload_model'],p)
            e50=abs(a/p['p50']-1);e95=abs(b/p['p95']-1)
            upload_out.append(dict(workload=p['workload'],n=p['n'],capacity=p['capacity'],
                payload_bytes=p['payload_bytes'],measured_p50=p['p50'],measured_p95=p['p95'],
                predicted_p50=a,predicted_p95=b,p50_error=e50,p95_error=e95,passed=e50<=.1 and e95<=.2))
        groups=defaultdict(list)
        for r in rows:
            if r['event']=='prefill_sample':groups[r['workload'],r['n'],r['query_tokens'],r['backend'],r['capacity']].append(r['timing']['ms'])
        for (w,n,q,backend,c),xs in groups.items():
            assert c==frozen['validation_plan']['capacity_by_workload'][w]
            assert len(xs)==frozen['validation_plan']['repeats']
            a,b=prediction(frozen['models'][backend],point(n,q,capacity=c))
            actual=statistics.median(xs);tail=quantile(xs,.95)
            out.append(dict(workload=w,n=n,capacity=c,query_tokens=q,backend=backend,measured_p50=actual,predicted_p50=a,
                measured_p95=tail,predicted_p95=b,p50_error=abs(a/actual-1),p95_error=abs(b/tail-1),
                passed=abs(a/actual-1)<=.1 and abs(b/tail-1)<=.2))
    expected={tuple(x) for x in frozen['validation_plan']['cases']}
    actual={(r['workload'],r['n'],r['query_tokens'],r['backend']) for r in out}
    assert len(out)==len(actual) and expected==actual,'incomplete independent prefill matrix'
    expected_upload={tuple(x) for x in frozen['validation_plan']['index_upload_cases']}
    actual_upload={(r['workload'],r['n'],r['capacity']) for r in upload_out}
    assert len(upload_out)==len(actual_upload) and expected_upload==actual_upload,'incomplete index upload matrix'
    groups=defaultdict(list)
    for r in out:groups[r['workload'],r['n'],r['query_tokens']].append(r)
    decisions=[]
    for (w,n,q),rows in groups.items():
        chosen=min(rows,key=lambda r:r['predicted_p50']);best=min(rows,key=lambda r:r['measured_p50'])
        regret=chosen['measured_p50']/best['measured_p50']-1
        decisions.append(dict(workload=w,n=n,query_tokens=q,chosen=chosen['backend'],best=best['backend'],regret=regret,passed=regret<=.05))
    return dict(status='passed' if out and all(r['passed'] for r in out+decisions+upload_out) else 'failed',
                predictor_sha256=sha(predictor),paths=out,decisions=decisions,index_upload_paths=upload_out,
                inputs=[dict(path=str(p),sha256=sha(p)) for p in paths])


def simulate(predictor,n,q,payload_bytes=None,validation=None,capacity=None):
    frozen=json.loads(predictor.read_text())
    assert frozen['source_sha256']=={name:sha(Path(name)) for name in SOURCES}
    capacity=min(1048576,n+512) if capacity is None else capacity
    if n==0 and capacity<512:raise ValueError("initial capacity below measured 512-token minimum")
    p=point(n,q,capacity=capacity);out=[]
    for backend,model in frozen['models'].items():
        a,b=prediction(model,p);out.append(dict(backend=backend,p50_ms=a,p95_ms=b))
    upload=None
    if payload_bytes is not None:
        a,b=predict_upload(frozen['index_upload_model'],upload_point(n,capacity,payload_bytes))
        upload=dict(p50_ms=a,p95_ms=b,payload_bytes=payload_bytes)
    certified=False
    if validation:
        gate=json.loads(validation.read_text());assert gate['predictor_sha256']==sha(predictor)
        certified=gate['status']=='passed'
    return dict(predictor_sha256=sha(predictor),n=n,capacity=capacity,query_tokens=q,prefill=out,index_upload=upload,
                recommendations_enabled=certified,choice=min(out,key=lambda r:r['p50_ms']) if certified else None,
                scope='four CPU threads; resident weights; one continuation plus optional index upload; no measured candidate timings required')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['fit','evaluate','simulate'])
    p.add_argument('--input',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--predictor',type=Path);p.add_argument('--validation-plan',type=Path)
    p.add_argument('--n',type=int);p.add_argument('--query-tokens',type=int);p.add_argument('--payload-bytes',type=int)
    p.add_argument('--validation',type=Path);p.add_argument('--capacity',type=int);a=p.parse_args()
    result=(fit(a.input,a.validation_plan) if a.action=='fit' else evaluate(a.input,a.predictor) if a.action=='evaluate'
            else simulate(a.predictor,a.n,a.query_tokens,a.payload_bytes,a.validation,a.capacity))
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')


if __name__=='__main__':main()
