"""Report training-only blocked CV with the same path thresholds as acceptance.

This is a diagnostic, never independent certification. Repeated runs remain
separate paths so an unstable repeat cannot disappear through pooling.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
from analysis.kimi_expanded_simulator import points,read,sha,fit_model,prediction,quantile


def diagnose(predictor):
    frozen=json.loads(predictor.read_text());families=defaultdict(list)
    for item in frozen['training']:
        path=Path(item['path']);assert sha(path)==item['sha256']
        for p in points(read(path)):
            assert p['dataset']=='train'
            families[p['family']].append(dict(p,source=str(path)))
    results=[]
    for family,pp in families.items():
        spec=frozen['training_cv'][family]
        folds=[('n',n) for n in sorted({p['n'] for p in pp})[1:-1]]
        folds += [('share',s) for s in sorted({p['share'] for p in pp})[1:-1]]
        for axis,value in folds:
            model=fit_model([p for p in pp if p[axis]!=value],spec['kind'],spec['ridge'])
            paths=defaultdict(list)
            for p in pp:
                if p[axis]==value:paths[p['source'],p['workload'],p['config']['name']].append(p)
            for (source,workload,config),group in paths.items():
                estimates=[prediction(model,p) for p in group]
                samples=[s for p in group for s in p['samples']]
                repeats={len(p['samples']) for p in group};assert len(repeats)==1
                totals=[sum(p['samples'][i] for p in group) for i in range(next(iter(repeats)))]
                e50=abs(statistics.median(p[0] for p in estimates)/statistics.median(samples)-1)
                e95=abs(statistics.median(p[1] for p in estimates)/quantile(samples,.95)-1)
                etotal=abs(sum(p[0] for p in estimates)/statistics.median(totals)-1)
                pass_fraction=sum(abs(pred[0]/p['p50']-1)<=.15 for p,pred in zip(group,estimates))/len(group)
                results.append(dict(family=family,axis=axis,held_value=value,source=source,workload=workload,config=config,
                    p50_error=e50,p95_error=e95,total_error=etotal,step_pass_fraction=pass_fraction,
                    passed=e50<=.1 and e95<=.2 and etotal<=.1 and pass_fraction>=.9))
    return dict(scope='training-only diagnostic; not independent acceptance',predictor_sha256=sha(predictor),
        count=len(results),failed_count=sum(not r['passed'] for r in results),paths=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictor',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=diagnose(args.predictor)
    with args.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='paths'}))
