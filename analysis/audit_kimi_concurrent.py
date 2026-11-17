"""Audit resident-model split evidence without turning failed gates into passes."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_frozen import tree_hashes, tensor_hash
from analysis.kimi_concurrent_simulator import read


def audit(root):
    expected_runs={'smoke-r1':'smoke.jsonl','calibration-r1':'calibrate.jsonl',
                   'calibration-clean-r1':'calibrate_clean.jsonl','refinement-r1':'refine.jsonl',
                   'validation-r1':'validate.jsonl'}
    for run,filename in expected_runs.items():
        assert (root/run/filename).is_file(), ('missing_run',run)
    expected_sources=set(expected_runs)|{'profiler-residue-r1'}
    assert {p.parent.name for p in root.glob('*/source.sha256')}==expected_sources
    expected_prefixes={'train4k-prefix.pt','train16k-prefix.pt','train32k-prefix.pt',
                       'train128k-prefix.pt','hold24k-prefix.pt','hold96k-prefix.pt'}
    assert {p.name for p in (root/'artifacts').glob('*-prefix.pt')}==expected_prefixes,'missing raw prefix assets'
    sources=[]
    for manifest in sorted(root.glob('*/source.sha256')):
        for line in manifest.read_text().splitlines():
            sha,name=line.split('  ',1)
            assert hashlib.sha256((manifest.parent/name).read_bytes()).hexdigest()==sha
        sources.append(dict(run=manifest.parent.name,status=(manifest.parent/'status').read_text().strip(),verified=True))
    assert all(s['status']=='COMPLETE' for s in sources), 'incomplete source run'
    runs=[];pairs=0;repeats=0;diagnostic_pairs=0;overlap=[];cross_run={};cross_run_pairs=0
    for path in sorted(root.glob('*/*.jsonl')):
        if path.name not in ('calibrate.jsonl','calibrate_clean.jsonl','refine.jsonl','validate.jsonl','smoke.jsonl'):continue
        rows=read(path);args=rows[0]['args'];mode=args['mode']
        trajectories=defaultdict(list);diags={}
        for r in rows:
            if r['event']=='trajectory':
                assert all(math.isfinite(s['ms']) and s['ms']>0 for s in r['samples'])
                assert math.isclose(r['total_ms'],sum(s['ms'] for s in r['samples']),rel_tol=1e-12)
                trajectories[(r['workload'],r['variant'])].append(r)
            if r['event']=='numerics':
                assert all(x['bit_equal'] for x in r['serial_concurrent']+r['repeats'])
                pairs+=len(r['serial_concurrent']);repeats+=len(r['repeats'])
            if r['event']=='runtime_check':
                masks=list(r['affinity'].values())
                assert all(v in ([0,1,2,3],[6,7,8,9]) for v in masks)
                assert sum(v==[0,1,2,3] for v in masks)>=4 and sum(v==[6,7,8,9] for v in masks)>=4
            if r['event']=='diagnostic':
                assert r['comparison']['bit_equal'];diags[(r['workload'],r['variant'])]=r
            if r['event']=='resident_trace':
                assert hashlib.sha256((path.parent/r['path']).read_bytes()).hexdigest()==r['sha256']
                overlap.append(dict(run=path.parent.name,workload=r['workload'],fraction=r['fraction'],
                                    execution=r['execution'],layers=len(r['overlap']),
                                    overlapping_layers=sum(x['gpu_kernel_overlap_us']>0 for x in r['overlap']),
                                    gpu_kernel_overlap_us=sum(x['gpu_kernel_overlap_us'] for x in r['overlap'])))
        for (w,v),d in diags.items():
            if mode!='smoke':
                fields={k:d[k] for k in ('selections','routes','logits_sha256')}
                if (w,v) in cross_run:
                    assert fields==cross_run[(w,v)], ('cross_process_drift',w,v)
                    cross_run_pairs+=1
                else:cross_run[(w,v)]=fields
            if not v.endswith('/serial'):continue
            c=diags[(w,v.removesuffix('/serial')+'/concurrent')]
            assert d['selections']==c['selections'] and d['routes']==c['routes'] and d['logits_sha256']==c['logits_sha256']
            diagnostic_pairs+=1
        for group in trajectories.values():
            assert sorted(r['repeat'] for r in group)==list(range(args['repeats']))
            assert len({r['logits_sha256'] for r in group})==1
            assert all(len(r['samples'])==(2 if mode=='smoke' else 32 if mode=='validate' else 16) for r in group)
        expected_workloads=({'train4k'} if mode=='smoke' else {'train4k','train16k','train32k','train128k'}
                            if mode in ('calibrate','calibrate_clean','refine') else {'hold24k','hold96k'})
        expected_shares=([0.,.375,1.] if mode=='smoke' else [0.,.25,.5,.75,1.] if mode in ('calibrate','calibrate_clean')
                         else [0.,.125,.25,.375,.5,.625,.75,.875,1.])
        expected={(w,f'{f}/{s}/{e}') for w in expected_workloads for f in (.1,1.)
                  for s in expected_shares for e in ('serial','concurrent')}
        expected_diags=expected
        if mode=='refine':
            expected={(w,'1.0/0.0/serial') for w in expected_workloads}
            expected.update((w,f'1.0/{s}/concurrent') for w in expected_workloads for s in (.1,.2,.3,.4))
            expected_diags={(w,f'1.0/{s}/{e}') for w in expected_workloads for s in (0.,.1,.2,.3,.4)
                            for e in ('serial','concurrent')}
        assert set(trajectories)==expected, (path,expected-set(trajectories),set(trajectories)-expected)
        assert set(diags)==expected_diags
        for workload in {w for w,v in trajectories}:
            saved=torch.load(path.parent/(workload+'-logits.pt'),weights_only=True)
            assert set(saved)=={v for w,v in diags if w==workload}, ('missing_raw_logits',workload)
            for variant,value in saved.items():
                assert tensor_hash(value)==diags[(workload,variant)]['logits_sha256']
                if (workload,variant) in trajectories:
                    assert tensor_hash(value)==trajectories[(workload,variant)][0]['logits_sha256']
                if variant.endswith('/serial'):
                    assert torch.equal(value,saved[variant.removesuffix('/serial')+'/concurrent'])
            del saved
        runs.append(dict(run=path.parent.name,mode=mode,variants=len(trajectories),
                         clean_samples=sum(len(r['samples']) for group in trajectories.values() for r in group),
                         verified_trajectories=sum(map(len,trajectories.values()))))
    residue=[]
    for name in ('profiler','sham'):
        path=root/'profiler-residue-r1'/(name+'.jsonl')
        rr=read(path);records=[r for r in rr if r['event']=='trajectory'];assert len(records)==54
        saved=torch.load(path.with_suffix('.pt'),weights_only=True)
        assert set(saved)=={r['variant'] for r in records}
        for variant,value in saved.items():
            assert all(tensor_hash(value)==r['logits_sha256'] for r in records if r['variant']==variant)
        residue.append(dict(process=name,trajectories=len(records),clean_samples=sum(len(r['samples']) for r in records),
                            saved_logits_verified=True))
    assert len(overlap)==20, 'missing resident traces'
    assert all(r['layers']==7 and r['overlapping_layers']==(7 if r['execution']=='concurrent' else 0)
               for r in overlap), 'resident CPU/GPU overlap mismatch'
    tensors=[]
    for path in sorted((root/'artifacts').glob('*-prefix.pt')):
        value=torch.load(path,weights_only=True)
        assert tree_hashes({k:v for k,v in value.items() if k!='hashes'})==value['hashes']
        tensors.append(dict(path=str(path.relative_to(root)),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return dict(sources=sources,runs=runs,prefixes=tensors,serial_concurrent_logit_pairs=pairs,
                within_process_repeat_comparisons=repeats,diagnostic_selection_query_output_route_pairs=diagnostic_pairs,
                cross_process_matching_diagnostic_pairs=cross_run_pairs,
                profiler_residue_controls=residue,
                overlap=overlap,status='evidence_integrity_passed_prediction_gate_separate')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    with a.output.open('x') as f:json.dump(audit(a.root),f,indent=2);f.write('\n')
