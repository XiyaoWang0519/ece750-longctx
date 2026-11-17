"""Audit raw expanded profiling evidence independently of prediction accuracy."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from bench.kimi_sim_frozen import tensor_hash,tree_hashes
from analysis.kimi_expanded_simulator import sha
from analysis.kimi_sim_predict import read


def audit_run(folder,require_archive=True):
    assert (folder/'status').read_text().strip()=='COMPLETE',folder
    if require_archive:
        for name,digest in json.loads((folder/'archive.sha256.json').read_text()).items():
            assert sha(folder/name)==digest,('archive hash',folder,name)
    for line in (folder/'source.sha256').read_text().splitlines():
        digest,name=line.split(None,1);assert sha(folder/name.strip())==digest,('source hash',folder,name)
    path=folder/('measure.jsonl' if (folder/'measure.jsonl').exists() else 'prefill.jsonl')
    rows=read(path);assert rows[-1]['event']=='complete',path
    start=rows[0];groups=defaultdict(list);outputs={};configs={};references=0;timings=0
    def output(workload):
        if workload not in outputs:
            suffix=f"-t{start['args']['threads']}-logits.pt" if path.name=='measure.jsonl' else '-prefill-logits.pt'
            outputs[workload]=torch.load(folder/(workload+suffix),weights_only=True)
        return outputs[workload]
    for r in rows:
        if r['event']=='trajectory':
            c=r['config'];configs[c['name']]=c;key=(r['workload'],c['name'])
            value=output(r['workload'])[c['name']]
            assert tensor_hash(value)==r['logits_sha256'] and torch.isfinite(value).all()
            assert value.shape[1]==len(r['samples'])==start['args']['steps']
            xs=[x['ms'] for x in r['samples']];assert all(math.isfinite(x) and x>0 for x in xs)
            assert abs(sum(xs)-r['total_ms'])<1e-8
            groups[key].append(r['repeat']);timings+=len(xs)
        elif r['event']=='prefill_sample':
            key=(r['workload'],r['query_tokens'],r['backend'])
            value=output(r['workload'])[str(r['query_tokens'])+'/'+r['backend']]
            assert tensor_hash(value)==r['logits_sha256'] and torch.isfinite(value).all()
            assert r['n']+r['query_tokens']<=r['capacity']<=1048576
            assert math.isfinite(r['timing']['ms']) and r['timing']['ms']>0
            groups[key].append(r['repeat']);timings+=1
        elif r['event']=='index_upload_sample':
            element_bytes=2 if r.get('index_format')=='bf16_exact' else 4
            expected=7*2*576*element_bytes*math.ceil(r['capacity']/16)
            assert r['payload_bytes']==expected,(r['payload_bytes'],expected)
            assert math.isfinite(r['timing']['ms']) and r['timing']['ms']>0
            groups[(r['workload'],'index_upload')].append(r['repeat']);timings+=1
        elif r['event']=='numeric_reference':
            assert r['comparison']['bit_equal']
            c=r['config'];reference=dict(c,prefetch=False,execution='serial')
            matches=[x for x in start['configs']] if 'configs' in start else list(configs.values())
            matches=[x for x in matches if all(x[k]==v for k,v in reference.items() if k!='name')]
            assert len(matches)==1
            values=output(r['workload']);assert torch.equal(values[c['name']],values[matches[0]['name']])
            references+=1
    repeats=start['args'].get('repeats',6)
    assert groups and all(sorted(v)==list(range(repeats)) for v in groups.values()),'missing/duplicate repetitions'
    return dict(folder=str(folder),data_sha256=sha(path),dataset=start['args']['dataset'],
                measured_paths=len(groups),formal_timings=timings,numeric_bit_equal_references=references,
                started=start['time'],finished=rows[-1]['time'],passed=True)


def audit_artifacts(folder,inventory):
    result=[]
    for name,meta in json.loads(inventory.read_text()).items():
        path=folder/name;assert path.stat().st_size==meta['bytes'] and sha(path)==meta['sha256']
        snapshot=torch.load(path,mmap=True,weights_only=True)
        assert tree_hashes({k:v for k,v in snapshot.items() if k!='hashes'})==snapshot['hashes'],name
        result.append(dict(name=name,n=snapshot['n'],sha256=meta['sha256'],passed=True))
        del snapshot
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--artifacts',type=Path);p.add_argument('--inventory',type=Path)
    p.add_argument('--allow-legacy-no-archive',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    runs=[audit_run(f,not a.allow_legacy_no_archive) for f in a.runs]
    artifacts=audit_artifacts(a.artifacts,a.inventory) if a.artifacts else []
    with a.output.open('x') as f:json.dump(dict(status='passed',runs=runs,artifacts=artifacts,
        scope='raw numeric/source/archive integrity only; does not replace independent timing and decision gates'),f,indent=2);f.write('\n')


if __name__=='__main__':main()
