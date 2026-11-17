"""Independently verify saved real-model inputs, partitions, payloads and logits."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import torch


def check(root):
    names=['run-r1','resident-repeat','resident-repeat-v2'];outs={}
    for name in names:
        rows=[json.loads(l) for l in (root/name/'resident.jsonl').read_text().splitlines()]
        ids=next(r for r in rows if r['event']=='model_input')
        assert hashlib.sha256(torch.tensor(ids['tokens'],dtype=torch.int64).numpy().tobytes()).hexdigest()==ids['input_sha256']
        out=torch.load(root/name/'model-logits.pt',map_location='cpu',weights_only=True);outs[name]=out
        for r in (r for r in rows if r['event']=='model_decode'):
            fraction,share=ast.literal_eval(r['variant']);assert out[r['variant']].argmax(-1).tolist()==r['top1']
            for d in r['dispatch']:
                assert d['cpu_tokens']==math.floor(d['selected_tokens']*share)
                assert d['kv_h2d_bytes']==d['gpu_tokens']*1152
                assert d['query_d2h_bytes']==(73728 if d['cpu_tokens'] else 0)
                assert d['partial_h2d_bytes']==(65664 if d['cpu_tokens'] else 0)
    result={'input_hashes_and_all_dispatch_payloads_verified':True,'comparisons':[]}
    for name in names[1:]:
        for k,v in outs[name].items():
            baseline=outs['run-r1'][k];delta=v-baseline
            result['comparisons'].append(dict(run=name,variant=k,bit_identical=bool(torch.equal(v,baseline)),
                relative_l2=float(delta.norm()/baseline.norm()),max_abs=float(delta.abs().max())))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x') as f:json.dump(check(a.root),f,indent=2);f.write('\n')
