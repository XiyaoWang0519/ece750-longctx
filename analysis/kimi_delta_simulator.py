"""Training-only relative decode simulator. Separate from the frozen GPU pipeline.

Fits within-capture contrasts; blocked, nested validation selects interpolation.
Empirical error bands are descriptive, not confidence intervals or certification.
"""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AXES = ('prefetch', 'execution', 'share')
METHODS = ('absolute_linear', 'absolute_log', 'delta_linear', 'delta_log', 'joint_geometry_0', 'joint_geometry_1', 'joint_geometry_4')
BASELINES = ('absolute_linear', 'absolute_log', 'joint_geometry_0')


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(data): return hashlib.sha256(data).hexdigest()


def inside(root, name):
    p = (root/name).resolve()
    require(p.is_relative_to(root.resolve()), 'Path outside repository')
    return p


def load_training(root, predictor, expected_sha):
    """No caller-supplied measurement paths; only SHA-bound training allowlist."""
    raw = inside(root, predictor).read_bytes()
    require(sha(raw) == expected_sha, 'Frozen predictor SHA mismatch')
    m = json.loads(raw)
    for name, digest in m['source_sha256'].items():
        require(sha(inside(root, name).read_bytes()) == digest, 'Frozen source changed')
    entries = m['training']; names = [str(inside(root, e['path'])) for e in entries]
    require(len(names) == len(set(names)), 'Duplicate training inputs')
    paths = []
    from analysis.kimi_expanded_simulator import points as geometric_points
    for entry in entries:
        name = entry['path']; data = inside(root, name).read_bytes()
        require(sha(data) == entry['sha256'], f'Training SHA mismatch: {name}')
        rows = [json.loads(l) for l in data.splitlines() if l.strip()]
        start = rows[0]; args = start['args']
        require(start['event'] == 'started' and rows[-1]['event'] == 'complete', 'Incomplete training run')
        require(args['dataset'] == 'train' and all(r.get('dataset', 'train') == 'train' for r in rows), 'Independent dataset forbidden')
        require(args['steps'] == 16, 'Only measured 16-step training trajectories supported')
        groups = defaultdict(list)
        for row in rows:
            if row['event'] == 'trajectory': groups[row['workload'], row['n'], row['config']['name']].append(row)
        geometry=defaultdict(list)
        for point in geometric_points(rows):
            geometry[point['workload'],point['n'],point['config']['name']].append(point['x'])
        for (w, n, label), rr in groups.items():
            require(sorted(r['repeat'] for r in rr) == list(range(args['repeats'])), 'Missing/duplicate repeats')
            require(all(r['config'] == rr[0]['config'] for r in rr), 'Config changed between repeats')
            for r in rr:
                xs = [s['ms'] for s in r['samples']]
                require(len(xs) == args['steps'] and all(math.isfinite(x) and x > 0 for x in xs), 'Invalid timings')
                require(abs(sum(xs)-r['total_ms']) < 1e-7, 'Invalid total')
            values = [r['total_ms'] for r in sorted(rr, key=lambda r:r['repeat'])]
            paths.append(dict(source=name, workload=w, n=n, threads=args['threads'], config=rr[0]['config'],
                              repeats=values, median=statistics.median(values), steps=16,
                              x=np.mean(geometry[w,n,label],axis=0).tolist()))
    return paths, entries


def config_key(p, omit=()):
    c = p['config']
    return (p['threads'],) + tuple(c[k] for k in ('backend', 'fraction', 'execution', 'prefetch', 'key_tile', 'share') if k not in omit)


def order(p, axis):
    v = p['config'][axis]
    return {'serial':0, 'concurrent':1}[v] if axis == 'execution' else v


def pairs(paths):
    out = []
    for axis in AXES:
        groups = defaultdict(list)
        for p in paths:
            if p['config']['backend'] != 'split': continue
            groups[p['source'], p['workload'], p['n'], config_key(p, (axis,))].append(p)
        for pp in groups.values():
            pp = sorted(pp, key=lambda p:order(p, axis))
            require(len({order(p, axis) for p in pp}) == len(pp), 'Duplicate configuration')
            for a,b in itertools.combinations(pp, 2):
                out.append(dict(axis=axis, a=a, b=b, gain=1-b['median']/a['median']))
    return out


def curve(points, x):
    ps = sorted(points); require(ps, 'Empty curve')
    if x < ps[0][0] or x > ps[-1][0]: return None
    for u,v in ps:
        if x == u: return v
    for (a,ya),(b,yb) in zip(ps, ps[1:]):
        if a < x < b: return ya+(yb-ya)*(x-a)/(b-a)
    return None


def surface(nodes, n, s, log_n):
    byn = defaultdict(list)
    for nn,ss,v in nodes: byn[nn].append((ss,v))
    ns = sorted(byn)
    if not ns or not ns[0] <= n <= ns[-1]: return None
    ends = [n] if n in byn else next(([a,b] for a,b in zip(ns,ns[1:]) if a<n<b), [])
    ys = [curve(byn[nn],s) for nn in ends]
    if not ends or any(y is None for y in ys): return None
    if len(ends) == 1: return ys[0]
    a,b = ends; w = math.log(n/a)/math.log(b/a) if log_n else (n-a)/(b-a)
    return ys[0]*(1-w)+ys[1]*w


def geometry_key(p):
    c=p['config'];return (p['threads'],c['backend'],c['fraction'],c['key_tile'])


def geometry_vector(p):
    x=np.asarray(p['x'],dtype=float)
    require(x.shape==(17,) and np.isfinite(x).all(),'Expected 17 finite trace features')
    mode=2*int(p['config']['execution']=='concurrent')+int(p['config']['prefetch'])
    out=np.zeros(85);out[:17]=x;out[17+17*mode:34+17*mode]=x
    return out


def fit_geometry(paths, data):
    groups=defaultdict(list);pair_groups=defaultdict(list);result={}
    for p in paths:
        if p['config']['backend']=='split':groups[geometry_key(p)].append(p)
    for pair in data:pair_groups[geometry_key(pair['a'])].append(pair)
    for key,pp in groups.items():
        if any('x' not in p for p in pp):continue
        X=np.asarray([geometry_vector(p) for p in pp]);y=np.asarray([p['median']/p['steps'] for p in pp])
        A=X/y[:,None];scale=np.maximum(np.linalg.norm(A,axis=0),1e-8);A=A/scale
        pair_rows=[];pair_values=[]
        for pair in pair_groups[key]:
            a,b=pair['a'],pair['b'];base=a['median']/a['steps'];other=b['median']/b['steps']
            pair_rows.append((geometry_vector(b)-geometry_vector(a))/base/scale)
            pair_values.append((other-base)/base)
        P=np.asarray(pair_rows);target=np.asarray(pair_values)
        gram=A.T@A;rhs=A.T@np.ones(len(pp));pg=P.T@P if len(P) else np.zeros_like(gram)
        pr=P.T@target if len(P) else np.zeros_like(rhs)
        for weight in (0,1,4):
            factor=weight*len(pp)/max(len(P),1)
            coef=np.linalg.solve(gram+factor*pg+.01*np.eye(85),rhs+factor*pr)/scale
            result[(weight,)+key]=dict(coef=coef.tolist(),minimum_n=min(p['n'] for p in pp),maximum_n=max(p['n'] for p in pp),
                 modes=sorted({(p['config']['execution'],p['config']['prefetch']) for p in pp}),
                 minimum_share=min(p['config']['share'] for p in pp),maximum_share=max(p['config']['share'] for p in pp))
    return result


def fit(paths):
    absolute = defaultdict(lambda:defaultdict(list))
    for p in paths:
        if p['config']['backend'] == 'split':
            absolute[config_key(p, ('share',))][p['n'],p['config']['share']].append(p['median'])
    absolute = {k:[(n,s,statistics.median(v)) for (n,s),v in sorted(g.items())] for k,g in absolute.items()}
    data = pairs(paths); raw = defaultdict(lambda:defaultdict(list)); share_groups = defaultdict(list)
    for p in data:
        a,b = p['a'],p['b'];axis = p['axis']
        key = (axis,)+config_key(a, (axis,'share'))
        if axis == 'share': share_groups[key,a['n']].append(p)
        else: raw[key][a['n'],a['config']['share']].append(math.log(b['median']/a['median']))
    delta = {k:[(n,s,statistics.median(v)) for (n,s),v in sorted(g.items())] for k,g in raw.items()}
    for (key,n), pp in share_groups.items():
        knots = sorted({p[side]['config']['share'] for p in pp for side in ('a','b')})
        # Every contrast is within one capture. Source offsets cancel; anchor is arbitrary.
        index = {s:i for i,s in enumerate(knots)}; X=[]; y=[];weights=[]
        source_counts = Counter(p['a']['source'] for p in pp)
        for p in pp:
            a,b = p['a'],p['b']; row=np.zeros(len(knots))
            row[index[a['config']['share']]]=-1;row[index[b['config']['share']]]=1
            X.append(row[1:]);y.append(math.log(b['median']/a['median']))
            weights.append(1/math.sqrt(source_counts[a['source']]))
        X=np.asarray(X)*np.asarray(weights)[:,None];y=np.asarray(y)*weights
        if np.linalg.matrix_rank(X) != len(knots)-1: continue  # disconnected contrasts cannot be aligned
        values=np.r_[0.,np.linalg.lstsq(X,y,rcond=None)[0]]
        delta.setdefault(key,[]).extend((n,s,float(v)) for s,v in zip(knots,values))
    return dict(absolute=absolute, delta=delta, geometry=fit_geometry(paths,data))


def predict(fitted, method, pair):
    require(method in METHODS, 'Unknown method')
    axis=pair['axis'];a,b=pair['a'],pair['b'];n=a['n'];log_n=method.endswith('_log')
    require(axis in AXES and n==b['n'] and config_key(a,(axis,))==config_key(b,(axis,)), 'Only one-factor, same-workload/thread comparisons supported')
    if method.startswith('joint_geometry'):
        group=fitted['geometry'].get((int(method.rsplit('_',1)[1]),)+geometry_key(a))
        if group is None or not group['minimum_n']<=n<=group['maximum_n']:return None
        for p in (a,b):
            c=p['config']
            if not group['minimum_share']<=c['share']<=group['maximum_share'] or [c['execution'],c['prefetch']] not in [list(x) for x in group['modes']]:return None
        values=[float(geometry_vector(p)@group['coef']) for p in (a,b)]
        if min(values)<=0:return None
        return 1-values[1]/values[0]
    if method.startswith('absolute'):
        values=[surface(fitted['absolute'].get(config_key(p,('share',)),[]),n,p['config']['share'],log_n) for p in (a,b)]
        if any(v is None or v<=0 for v in values): return None
        return 1-values[1]/values[0]
    key=(axis,)+config_key(a,(axis,'share'));nodes=fitted['delta'].get(key,[])
    if axis == 'share':
        values=[surface(nodes,n,p['config']['share'],log_n) for p in (a,b)]
        if any(v is None for v in values): return None
        log_ratio=values[1]-values[0]
    else:
        log_ratio=surface(nodes,n,a['config']['share'],log_n)
        if log_ratio is None:return None
        if order(a,axis)>order(b,axis):log_ratio=-log_ratio
    return 1-math.exp(log_ratio)


def folds(paths):
    lengths=sorted({p['n'] for p in paths});shares=sorted({p['config']['share'] for p in paths if p['config']['backend']=='split'})
    return [('n',n) for n in lengths[1:-1]]+[('share',s) for s in shares[1:-1]]


def held(p, fold):
    axis,v=fold
    return p['n']==v if axis=='n' else p['config']['backend']=='split' and p['config']['share']==v


def partition(paths, exclusions):
    return [p for p in paths if not any(held(p,f) for f in exclusions)]


def evaluate_fold(paths, exclusions, test_fold, cache):
    base=partition(paths,exclusions); train=partition(base,[test_fold])
    key=tuple(sorted(exclusions+[test_fold]));fitted=cache.get(key)
    if fitted is None:fitted=fit(train);cache[key]=fitted
    out=[];skipped=0
    for p in pairs(base):
        if not (held(p['a'],test_fold) or held(p['b'],test_fold)):continue
        ys={m:predict(fitted,m,p) for m in METHODS}
        if any(y is None for y in ys.values()):skipped+=1;continue
        out.append(dict(axis=p['axis'],actual=p['gain'],predictions=ys,pair=p))
    return out,skipped


def selection(paths, exclusions, cache):
    residuals={axis:{m:[] for m in METHODS} for axis in AXES}
    fold_means={axis:{m:[] for m in METHODS} for axis in AXES}
    for f in folds(partition(paths,exclusions)):
        rows,_=evaluate_fold(paths,exclusions,f,cache)
        for axis in AXES:
            group=[r for r in rows if r['axis']==axis]
            if not group:continue
            for m in METHODS:
                errors=[abs(r['predictions'][m]-r['actual']) for r in group]
                residuals[axis][m].extend(errors);fold_means[axis][m].append(statistics.mean(errors))
    out={}
    for axis in AXES:
        scores={m:statistics.median(fold_means[axis][m]) for m in METHODS if fold_means[axis][m]}
        require(scores,'Insufficient inner validation')
        winner=min(scores,key=lambda m:(scores[m],m));baseline=min(BASELINES,key=lambda m:(scores[m],m))
        out[axis]=dict(method=winner,baseline=baseline,scores=scores,
                       empirical_error_band=float(np.quantile(residuals[axis][winner],.95)),
                       inner_residual_count=len(residuals[axis][winner]))
    return out


def metrics(rows):
    if not rows:return dict(count=0)
    result={'count':len(rows)}
    for key in ('baseline','candidate'):
        errors=[abs(r[key]-r['actual']) for r in rows]
        result[key]=dict(median_error_pp=100*statistics.median(errors),p95_error_pp=100*float(np.quantile(errors,.95)),
                         max_error_pp=100*max(errors),sign_correct=sum(r[key]*r['actual']>0 for r in rows))
    resolved=[r for r in rows if abs(r['candidate'])>r['band']]
    result['resolved_count']=len(resolved);result['resolved_sign_correct']=sum(r['candidate']*r['actual']>0 for r in resolved)
    result['empirical_band_coverage']=sum(abs(r['candidate']-r['actual'])<=r['band'] for r in rows)/len(rows)
    return result


def validate(paths):
    cache={};results=[];details=[]
    for outer in folds(paths):
        chosen=selection(paths,[outer],cache)
        rows,skipped=evaluate_fold(paths,[],outer,cache)
        for r in rows:
            s=chosen[r['axis']];p=r['pair']
            results.append(dict(axis=r['axis'],fold=list(outer),source=p['a']['source'],workload=p['a']['workload'],
              n=p['a']['n'],threads=p['a']['threads'],a=p['a']['config'],b=p['b']['config'],actual=r['actual'],
              candidate=r['predictions'][s['method']],baseline=r['predictions'][s['baseline']],
              method=s['method'],band=s['empirical_error_band']))
        details.append(dict(fold=list(outer),evaluated=len(rows),outside_common_support=skipped,selection=chosen))
        print(json.dumps({'fold':outer,'evaluated':len(rows),'skipped':skipped}),flush=True)
    selected=selection(paths,[],cache)
    return dict(status='training_only_nested_cv_not_independent',all_comparisons=metrics(results),
        small_actual_2_to_3_percent=metrics([r for r in results if .02<=abs(r['actual'])<=.03]),
        small_predicted_2_to_3_percent=metrics([r for r in results if .02<=abs(r['candidate'])<=.03]),
        by_axis={a:metrics([r for r in results if r['axis']==a]) for a in AXES},
        small_actual_by_axis={a:metrics([r for r in results if r['axis']==a and .02<=abs(r['actual'])<=.03]) for a in AXES},
        folds=details,selection=selected,comparisons=results,
        limitations=['Training-only, correlated pair observations; not independent sample counts or confidence guarantees.',
                     'Whole length/share groups withheld across all files; interpolation only; endpoints not validated.',
                     'Inner CV chooses methods and error bands without outer labels. Frozen full-data coefficients never reused in CV.',
                     'Only same-thread one-factor split-backend 16-step comparisons; no prefill or queue timing validation.'])


def serializable(fitted):
    return {kind:[dict(key=list(k),nodes=v) for k,v in groups.items()] for kind,groups in fitted.items()}


def restored(model):
    return {kind:{tuple(r['key']):r['nodes'] for r in rows} for kind,rows in model['surfaces'].items()}


def query_features(model,query,root):
    from analysis.kimi_expanded_simulator import schedule_features
    from analysis.kimi_sim_predict import block_geometry
    require('trace' in query and 'workload' in query,'Geometry method requires registered training trace and workload')
    path=inside(root,query['trace']);entries=[e for e in model['training'] if inside(root,e['path'])==path]
    require(len(entries)==1,'Not a registered training trace')
    raw=path.read_bytes();require(sha(raw)==entries[0]['sha256'],'Training trace SHA changed')
    rows=[json.loads(l) for l in raw.splitlines() if l.strip()];start=rows[0]
    require(start['args']['dataset']=='train' and rows[-1]['event']=='complete','Only complete training trace allowed')
    require(start['args']['steps']==16 and start['args']['threads']==query['threads'],'Training trace context mismatch')
    features=[]
    for which in ('baseline','candidate'):
        c=query[which];traces=[r for r in rows if r['event']=='baseline_trace' and r['workload']==query['workload'] and r['fraction']==c['fraction']]
        require(len(traces)==1 and traces[0]['n']==query['n'],'Missing matching baseline trace')
        xx=[]
        for step in range(16):
            selection=[r for r in traces[0]['selections'] if r['step']==step]
            require(len(selection)==7 and len({r['layer'] for r in selection})==7,'Invalid seven-layer trace')
            g=[block_geometry(r['blocks'],query['n']+step+1,c['share'],tile=c['key_tile']) for r in selection]
            xx.append(schedule_features(c,g,query['n']+step+1,step))
        features.append(np.mean(xx,axis=0).tolist())
    return features


def compare(model, query, root=ROOT):
    require(model['schema_version']==1 and model['status']=='training_only_candidate_requires_new_independent_validation','Invalid model')
    require({'n','threads','baseline','candidate'}<=set(query) and not set(query)-{'n','threads','baseline','candidate','trace','workload'},'Expected n, threads, baseline, candidate and optional trace/workload')
    require(type(query['n']) is int and query['n']>0 and type(query['threads']) is int,'Invalid context/threads')
    a=dict(n=query['n'],threads=query['threads'],config=query['baseline']);b=dict(n=query['n'],threads=query['threads'],config=query['candidate'])
    fields={'backend','fraction','execution','prefetch','key_tile','share'}
    for p in (a,b):
        c=p['config'];require(set(c)==fields,'Unexpected configuration fields')
        require(c['backend']=='split' and c['fraction'] in (.1,1.) and c['execution'] in ('serial','concurrent') and type(c['prefetch']) is bool and c['key_tile']==4096 and type(c['share']) in (int,float) and 0<=c['share']<=1,'Unsupported configuration')
    differences=[axis for axis in AXES if a['config'][axis]!=b['config'][axis]]
    require(len(differences)==1,'Exactly one factor must differ')
    axis=differences[0];selected=model['selection'][axis]
    if selected['method'].startswith('joint_geometry'):
        a['x'],b['x']=query_features(model,query,root)
    value=predict(restored(model),selected['method'],dict(axis=axis,a=a,b=b))
    require(value is not None,'Outside measured interpolation support')
    band=selected['empirical_error_band']
    # New uncertainty-aware interface; does not silently change workload v1 timings.
    return dict(status='development_prediction_not_independently_validated',axis=axis,method=selected['method'],
                predicted_time_reduction=value,empirical_gain_range=[value-band,value+band],
                resolution='unresolved',
                empirical_direction='candidate_faster' if value>band else 'candidate_slower' if value < -band else 'overlaps_zero',
                resolution_reason='Training validation did not demonstrate reliable 2-3% resolution; candidate not promoted',
                recommendations_enabled=False,requires_new_independent_validation=True,
                uncertainty_label='Training blocked-CV empirical error range; not a confidence interval or guarantee',
                scope='Same measured hardware and kernels, fixed 16-step decode; interpolation only')


def main():
    ap=argparse.ArgumentParser(description=__doc__);sp=ap.add_subparsers(dest='command',required=True)
    train=sp.add_parser('train');train.add_argument('--bundle',type=Path,required=True);train.add_argument('--output-dir',type=Path,required=True)
    cmp=sp.add_parser('compare');cmp.add_argument('--model',type=Path,required=True);cmp.add_argument('--query',type=Path,required=True);cmp.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.command=='train':
        require(not args.output_dir.exists(),'Use fresh output directory')
        bundle=json.loads(args.bundle.read_text());entry=bundle['decode']
        data,inputs=load_training(ROOT,entry['path'],entry['sha256'])
        print(json.dumps({'training_files':len(inputs),'training_paths':len(data)}),flush=True)
        report=validate(data)
        noise=[(max(p['repeats'])-min(p['repeats']))/p['median'] for p in data]
        report['repeat_spread']=dict(median_range_fraction=statistics.median(noise),p95_range_fraction=float(np.quantile(noise,.95)),
                                    over_2_percent=sum(v>.02 for v in noise),paths=len(noise),note='Within-capture range; not cross-run noise estimate')
        model=dict(schema_version=1,status='training_only_candidate_requires_new_independent_validation',
                   selection=report['selection'],surfaces=serializable(fit(data)),training=inputs,
                   parent_predictor=entry,source_sha256=sha(Path(__file__).read_bytes()),
                   protocol='Whole-group nested length/share CV; same-capture log contrasts; no independent data',
                   promoted=False,small_effect_resolution_validated=False)
        report['training_inputs']=inputs;report['source_sha256']=model['source_sha256']
        report['promotion']=dict(promoted=False,two_to_three_percent_resolution='not_demonstrated',
            reason='Exploratory training-only candidate; neither original simulator nor frozen acceptance pipeline replaced')
        args.output_dir.mkdir(parents=True)
        (args.output_dir/'validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        (args.output_dir/'model.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('comparisons','folds','training_inputs')},indent=2),flush=True)
    else:
        require(not args.output.exists(),'Use fresh output')
        model=json.loads(args.model.read_text());require(model['source_sha256']==sha(Path(__file__).read_bytes()),'Candidate source changed')
        r=compare(model,json.loads(args.query.read_text()))
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as f:json.dump(r,f,indent=2);f.write('\n')
        print(json.dumps(r,indent=2))

if __name__=='__main__': main()
