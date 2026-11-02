#!/usr/bin/env python3
"""Audit per-step block coverage for the two fixed 32K diagnostic cases."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def summarize(run, pilot):
    raw=(run/'events.jsonl').read_bytes()
    es=[json.loads(x) for x in raw.splitlines() if x.strip()]
    old=[json.loads(x) for x in (pilot/'events.jsonl').read_text().splitlines() if x.strip()]
    qs=[e for e in es if e['event']=='quality']
    trace=[e for e in es if e['event']=='selected_blocks']
    assert (run/'status').read_text().strip()=='COMPLETE' and es[-1]['event']=='experiment_complete'
    assert len(qs)==4 and {(q['sample'],q['policy']) for q in qs}=={(i,p) for i in (4,11) for p in ('full','block10')}
    cases=[]
    for sample in (4,11):
        f=next(q for q in qs if q['sample']==sample and q['policy']=='full')
        s=next(q for q in qs if q['sample']==sample and q['policy']=='block10')
        prior={q['policy']:q for q in old if q['event']=='quality' and q['sample']==sample and q['context_budget']==32768 and q['task']=='two_hop'}
        assert f['prompt_sha256']==s['prompt_sha256']==prior['full']['prompt_sha256']
        spans=next(e for e in es if e['event']=='target_spans' and e['sample']==sample)['spans']
        rows=[e for e in trace if e['sample']==sample]
        layers=sorted({r['layer'] for r in rows});assert layers==[3,7,11,15,19,23,26]
        expected={(step,layer) for step in range(s['generated_tokens']) for layer in layers}
        assert len(rows)==len(expected) and {(r['step'],r['layer']) for r in rows}==expected
        for r in rows:
            assert r['input_token']==s['generated_ids'][r['step']]
            assert len(r['selected_ids'])==len(set(r['selected_ids']))
            for i,span in enumerate(spans):
                assert r['target_fact_coverage'][i]['all_blocks_selected']==set(span['blocks']).issubset(r['selected_ids'])
        divergence=next((i for i,(a,b) in enumerate(zip(f['generated_ids'],s['generated_ids'])) if a!=b),None)
        if divergence is None and len(f['generated_ids'])!=len(s['generated_ids']):divergence=min(len(f['generated_ids']),len(s['generated_ids']))
        per_layer=[]
        for layer in layers:
            rr=[r for r in rows if r['layer']==layer]
            per_layer.append({'layer':layer,'steps':len(rr),
                'first_hop_full_coverage_steps':sum(r['target_fact_coverage'][0]['all_blocks_selected'] for r in rr),
                'second_hop_full_coverage_steps':sum(r['target_fact_coverage'][1]['all_blocks_selected'] for r in rr),
                'second_hop_first_missing_step':next((r['step'] for r in rr if not r['target_fact_coverage'][1]['all_blocks_selected']),None)})
        cases.append({'sample':sample,'prompt_sha256':s['prompt_sha256'],'target_spans':spans,
            'full_reproduced_prior_ids':f['generated_ids']==prior['full']['generated_ids'],
            'selected_reproduced_prior_ids':s['generated_ids']==prior['block10']['generated_ids'],
            'first_divergent_output_step':divergence,
            'coverage_forward_producing_first_divergent_token':[r for r in rows if divergence is not None and r['step']==divergence-1],
            'coverage_first_decode_step':[r for r in rows if r['step']==0],
            'per_layer':per_layer,'full_correct':f['correct'],'selected_correct':s['correct'],
            'selected_hit_output_limit':s['hit_output_limit'],'selected_prediction':s['prediction'],
            'trace_rows':len(rows)})
    return {'status':'COMPLETE','events_sha256':hashlib.sha256(raw).hexdigest(),'quality_rows':len(qs),
        'trace_rows':len(trace),'cases':cases,'limits':[
            'Trace overhead invalidates timing comparisons.',
            'Fact blocks are identified only for offline auditing, never supplied to the selection policy.',
            'Coverage shows actual omissions but not causal necessity. Full prefill/KDA can retain information.',
            'Different greedy outputs produce different queries; omission after divergence alone cannot explain its cause.',
            'No selector optimization, forced-coverage rescue, or 1M experiment is included.']}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();args.output.write_text(json.dumps(summarize(args.run,args.pilot),ensure_ascii=False,indent=2)+'\n')
