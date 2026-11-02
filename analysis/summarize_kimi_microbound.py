#!/usr/bin/env python3
"""Offline audit: full vs original10% vs micro-bound10%, heldout separate."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics


def summarize(run, prior):
    raw=(run/'events.jsonl').read_bytes();es=[json.loads(x) for x in raw.splitlines() if x.strip()]
    perf=[x for x in es if x['event']=='performance'];quality=[x for x in es if x['event']=='quality']
    policy=('full','old10','fine10');lengths=(32768,131072)
    pk={(x['context_budget'],x['mode'],x['repeat'],x['policy']):x for x in perf}
    qk={(x['context_budget'],x['task'],x['sample'],x['policy']):x for x in quality}
    expected_p={(n,m,r,p) for n in lengths for m in ('teacher_forced','greedy') for r in range(3) for p in policy}
    expected_q={(n,t,i,p) for n in lengths for t in ('needle','two_hop') for i in range(14 if t=='two_hop' else 12) for p in policy}
    complete=(run/'status').read_text().strip()=='COMPLETE' and es[-1]['event']=='experiment_complete'
    audit={'complete':complete,'performance_rows':len(perf),'quality_rows':len(quality),'all_cells':set(pk)==expected_p and set(qk)==expected_q,'no_duplicates':len(pk)==len(perf) and len(qk)==len(quality)}
    assert all(audit[k] for k in ('complete','all_cells','no_duplicates'))
    stops=set(next(e for e in es if e['event']=='loaded')['stop_ids'])
    for q in quality:
        assert not q['selector_uses_answer'] and not q['full_scan_oracle']
        assert len(q['generated_ids'])==q['generated_tokens'] and not (stops & set(q['generated_ids']))
        if q['hit_output_limit']:assert q['stop_id'] is None and q['generated_tokens']==256
        else:assert q['stop_id'] in stops
        codes=set(re.findall(r'(?<!\d)\d{7}(?!\d)',q['prediction']));assert q['correct']==(codes=={q['answer']})
    timings=[]
    for n in lengths:
        for m in ('teacher_forced','greedy'):
            for p in policy[1:]:
                full=[pk[n,m,r,'full'] for r in range(3)];selected=[pk[n,m,r,p] for r in range(3)]
                assert all(f['prefix_sha256']==s['prefix_sha256'] for f,s in zip(full,selected))
                ratios=[s['tokens_per_second']/f['tokens_per_second'] for f,s in zip(full,selected)]
                timings.append({'context_budget':n,'mode':m,'policy':p,'paired_speedups':ratios,'median_speedup':statistics.median(ratios),
                    'full_ms':statistics.median(f['latency_ms']['mean'] for f in full),'selected_ms':statistics.median(s['latency_ms']['mean'] for s in selected),
                    'payload_fraction':statistics.mean(s['traffic']['kv_h2d_bytes']/s['traffic']['full_kv_h2d_bytes'] for s in selected),
                    'index_bytes':max(s['index_bytes'] for s in selected),
                    'max_peak_allocated_bytes':max(s['memory']['peak_allocated_bytes'] for s in selected) if 'peak_allocated_bytes' in selected[0]['memory'] else None})
    groups=[]
    for n in lengths:
        for task in ('needle','two_hop'):
            for cohort in ('development','heldout'):
                ids=[i for i in range(14 if task=='two_hop' else 12) if ('development' if task=='two_hop' and i<2 else 'heldout')==cohort]
                if not ids:continue
                for p in policy:
                    ff=[qk[n,task,i,'full'] for i in ids];ss=[qk[n,task,i,p] for i in ids]
                    assert all(f['prompt_sha256']==s['prompt_sha256'] for f,s in zip(ff,ss))
                    groups.append({'context_budget':n,'task':task,'cohort':cohort,'policy':p,'samples':len(ids),
                        'full_correct':sum(f['correct'] for f in ff),'correct':sum(s['correct'] for s in ss),
                        'lost_full_correct':sum(f['correct'] and not s['correct'] for f,s in zip(ff,ss)),
                        'target_present':sum(s['answer'] in set(re.findall(r'(?<!\d)\d{7}(?!\d)',s['prediction'])) for s in ss),
                        'capped':sum(s['hit_output_limit'] for s in ss),'normal_stops':sum(not s['hit_output_limit'] for s in ss)})
    old=[json.loads(x) for x in (prior/'events.jsonl').read_text().splitlines() if x.strip()];development=[]
    for n in lengths:
        for i in (0,1):
            spans=next(e for e in es if e['event']=='target_spans' and e['context_budget']==n and e['sample']==i)['spans']
            for p in ('old10','fine10'):
                q=qk[n,'two_hop',i,p];full=qk[n,'two_hop',i,'full']
                rows=[e for e in es if e['event']=='selected_blocks' and e['context_budget']==n and e['sample']==i and e['policy']==p]
                expected={(step,layer) for step in range(q['generated_tokens']) for layer in (3,7,11,15,19,23,26)}
                assert len(rows)==len(expected) and {(r['step'],r['layer']) for r in rows}==expected
                coverage=[]
                for span in spans:
                    coverage.append({'target_blocks':span['blocks'],'covered_calls':sum(set(span['blocks'])<=set(r['selected_ids']) for r in rows),'layer_calls':len(rows)})
                prior_id=(4,11)[i]
                reference=next((e for e in old if e['event']=='quality' and e['sample']==prior_id and e['policy']=='block10'),None) if n==32768 else None
                development.append({'context_budget':n,'sample':i,'original_sample':prior_id,'policy':p,'correct':q['correct'],'capped':q['hit_output_limit'],
                    'coverage':coverage,'old_control_reproduced':q['generated_ids']==reference['generated_ids'] if reference and p=='old10' else None,
                    'full_control_reproduced':full['generated_ids']==next(e for e in old if e['event']=='quality' and e['sample']==prior_id and e['policy']=='full')['generated_ids'] if n==32768 else None})
    held=[g for g in groups if g['cohort']=='heldout' and g['policy']=='fine10'];speed=[t for t in timings if t['context_budget']==131072 and t['policy']=='fine10']
    quality_ok=all(g['full_correct']/g['samples']>=.8 and not g['lost_full_correct'] and not g['capped'] for g in held)
    speed_ok=all(t['median_speedup']>=1.10 and min(t['paired_speedups'])>1.05 and t['payload_fraction']<=.75 for t in speed)
    return {'audit':audit,'events_sha256':hashlib.sha256(raw).hexdigest(),'timings':timings,'quality':groups,'development':development,
        'assessment':{'heldout_gate_pass':quality_ok,'speed_gate_pass':speed_ok,'both_pass':quality_ok and speed_ok,'automatic_1m_allowed':False},
        'limits':['Synthetic decode-only, common complete prefill and shared first output token.','16token bounds add GPU index memory and score/update work; measured decode includes them.','All policies retain both indexes for paired resets; original10% updates coarse only, new10% updates both.','Development cases and heldout cases reported separately. Same seeds reused across lengths.','Development trace overhead is excluded from separate performance measurement. No quality-loop timing claim.','Answer-presence is diagnostic only, original distinct-code and normal-stop requirements unchanged.','No answer/fact positions passed to selector; recorded development spans are used offline.']}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.write_text(json.dumps(summarize(a.run,a.prior),ensure_ascii=False,indent=2)+'\n')
