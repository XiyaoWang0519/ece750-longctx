#!/usr/bin/env python3
"""Audit the bounded, ground-truth second-hop block intervention."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def summarize(run, prior):
    raw=(run/'events.jsonl').read_bytes()
    es=[json.loads(x) for x in raw.splitlines() if x.strip()]
    before=[json.loads(x) for x in (prior/'events.jsonl').read_text().splitlines() if x.strip()]
    assert (run/'status').read_text().strip()=='COMPLETE' and es[-1]['event']=='experiment_complete'
    quality=[e for e in es if e['event']=='quality']
    assert len(quality)==6 and {(q['sample'],q['policy']) for q in quality}=={(i,p) for i in (4,11) for p in ('full','block10','block10_rescue')}
    stops=set(next(e for e in es if e['event']=='loaded')['stop_ids'])
    cases=[]
    for sample in (4,11):
        rows={q['policy']:q for q in quality if q['sample']==sample}
        old={q['policy']:q for q in before if q['event']=='quality' and q['sample']==sample}
        assert all(q['prompt_sha256']==old['full']['prompt_sha256'] for q in rows.values())
        spans=next(e for e in es if e['event']=='target_spans' and e['sample']==sample)['spans']
        target=set(spans[1]['blocks']);assert len(target)==1
        policies={}
        for name,q in rows.items():
            codes=set(re.findall(r'(?<!\d)\d{7}(?!\d)',q['prediction']))
            assert q['correct']==(codes=={q['answer']}) and len(q['generated_ids'])==q['generated_tokens']
            assert not (stops & set(q['generated_ids']))
            assert q['stop_id'] in stops if not q['hit_output_limit'] else q['stop_id'] is None and q['generated_tokens']==256
            assert q['selector_uses_answer']==(name=='block10_rescue')
            traces=[e for e in es if e['event']=='selected_blocks' and e['sample']==sample and e['policy']==name]
            if name!='full':
                layers=[3,7,11,15,19,23,26]
                expected={(i,l) for i in range(q['generated_tokens']) for l in layers}
                assert len(traces)==len(expected) and {(e['step'],e['layer']) for e in traces}==expected
                for e in traces:
                    base=set(e['baseline_selected_ids']);selected=set(e['selected_ids']);added=set(e['added_second_hop_blocks'])
                    assert e['input_token']==q['generated_ids'][e['step']]
                    assert added==(target-base if name=='block10_rescue' else set())
                    assert selected==base|added
                    assert len(e['selected_ids'])==len(selected)
                    if name=='block10_rescue':assert target<=selected and e['target_fact_coverage'][1]['all_blocks_selected']
            policies[name]={'correct':q['correct'],'target_present':q['answer'] in codes,'distinct_codes':sorted(codes),
                'normal_stop':not q['hit_output_limit'],'stop_id':q['stop_id'],'generated_tokens':q['generated_tokens'],
                'prediction':q['prediction'],'reproduced_prior_ids':q['generated_ids']==old[name]['generated_ids'] if name in old else None,
                'trace_rows':len(traces),'layer_calls_with_added_block':sum(bool(e['added_second_hop_blocks']) for e in traces),
                'additional_blocks':sum(len(e['added_second_hop_blocks']) for e in traces),
                'second_hop_covered_layer_calls':sum(e['target_fact_coverage'][1]['all_blocks_selected'] for e in traces)}
        # With the same query, original selection must agree before interventions
        # have had a chance to change the hidden state. Layer3, step0 is such a call.
        first={name:next(e for e in es if e['event']=='selected_blocks' and e['sample']==sample and e['policy']==name and e['step']==0 and e['layer']==3) for name in ('block10','block10_rescue')}
        assert first['block10']['baseline_selected_ids']==first['block10_rescue']['baseline_selected_ids']
        cases.append({'sample':sample,'target_spans':spans,'policies':policies,
            'rescued_correct_and_normal_stop':policies['block10_rescue']['correct'] and policies['block10_rescue']['normal_stop'],
            'original_control_reproduced':all(policies[n]['reproduced_prior_ids'] for n in ('full','block10'))})
    return {'status':'COMPLETE','events_sha256':hashlib.sha256(raw).hexdigest(),'quality_rows':6,'cases':cases,
        'interpretation_limits':[
            'Ground-truth target-block oracle; no production selector or speed result.',
            'No blocks are removed. Budget rises by at most one128-token block per MLA layer forward.',
            'Once outputs or layer hidden states diverge, natural selected IDs may also differ; this is downstream of the intervention.',
            'Same full prefill and KDA snapshot; first output token shared; output cap and scoring unchanged.',
            'Six outputs on two fixed failures cannot establish broad quality equivalence or 1M generalization.',
            'If rescue fails, second-hop coverage alone is insufficient; first-hop and other omitted history may still matter.']}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.write_text(json.dumps(summarize(a.run,a.prior),ensure_ascii=False,indent=2)+'\n')
