#!/usr/bin/env python3
"""Audit paired real1M decode performance and four shared-passage questions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics


def summarize(run):
    raw=(run/'events.jsonl').read_bytes();es=[json.loads(x) for x in raw.splitlines() if x.strip()]
    started=next(e for e in es if e['event']=='started');stops=set(next(e for e in es if e['event']=='loaded')['stop_ids'])
    perf=[e for e in es if e['event']=='performance'];quality=[e for e in es if e['event']=='quality']
    pk={(e['mode'],e['repeat'],e['policy']):e for e in perf}
    qk={(e['task'],e['sample'],e['policy']):e for e in quality}
    expected_p={(m,r,p) for m in ('teacher_forced','greedy') for r in range(3) for p in ('full','fine10')}
    expected_q={(t,i,p) for t in ('needle','two_hop') for i in range(2) for p in ('full','fine10')}
    complete=(run/'status').read_text().strip()=='COMPLETE' and es[-1]['event']=='experiment_complete'
    audit={'complete':complete,'performance_rows':len(perf),'quality_rows':len(quality),'all_cells':set(pk)==expected_p and set(qk)==expected_q,'no_duplicates':len(pk)==len(perf) and len(qk)==len(quality),'real_1m_milestone':any(e['event']=='milestone_passed' and e.get('total_tokens')==1048576 and e.get('real_checkpoint_1M_pass') and not e.get('cache_replay',True) for e in es)}
    assert all(audit[k] for k in ('complete','all_cells','no_duplicates','real_1m_milestone'))
    assert not started['suite']['cache_replay'] and started['suite']['common_tokens']==1048064
    common=next(e for e in es if e['event']=='common_prefill_complete');assert common['tokens']==1048064 and not common['cache_replay']
    timing=[]
    for mode in ('teacher_forced','greedy'):
        ff=[pk[mode,r,'full'] for r in range(3)];ss=[pk[mode,r,'fine10'] for r in range(3)]
        assert all(f['prefix_sha256']==s['prefix_sha256'] for f,s in zip(ff,ss))
        ratios=[s['tokens_per_second']/f['tokens_per_second'] for f,s in zip(ff,ss)]
        timing.append({'mode':mode,'paired_speedups':ratios,'median_speedup':statistics.median(ratios),
            'full_median_ms':statistics.median(f['latency_ms']['mean'] for f in ff),'fine_median_ms':statistics.median(s['latency_ms']['mean'] for s in ss),
            'full_median_tps':statistics.median(f['tokens_per_second'] for f in ff),'fine_median_tps':statistics.median(s['tokens_per_second'] for s in ss),
            'payload_fraction':statistics.mean(s['traffic']['kv_h2d_bytes']/s['traffic']['full_kv_h2d_bytes'] for s in ss),
            'full_payload_bytes_per_token':statistics.mean(f['traffic']['kv_h2d_bytes']/64 for f in ff),
            'fine_payload_bytes_per_token':statistics.mean(s['traffic']['kv_h2d_bytes']/64 for s in ss),
            'index_gpu_bytes':ss[0]['index_bytes'],
            'max_peak_allocated_bytes':max(e['memory']['peak_allocated_bytes'] for e in ff+ss)})
    cases=[]
    for task in ('needle','two_hop'):
        for i in range(2):
            f=qk[task,i,'full'];s=qk[task,i,'fine10'];assert f['prompt_sha256']==s['prompt_sha256']
            assert f['generated_ids'][:1]==s['generated_ids'][:1]
            assert f['prompt_tokens']==s['prompt_tokens'] and 1048000<f['prompt_tokens']<=1048320
            for q in (f,s):
                assert not q['selector_uses_answer'] and not q['full_scan_oracle']
                assert len(q['generated_ids'])==q['generated_tokens'] and not (stops&set(q['generated_ids']))
                if q['hit_output_limit']:assert q['stop_id'] is None and q['generated_tokens']==256
                else:assert q['stop_id'] in stops
                codes=set(re.findall(r'(?<!\d)\d{7}(?!\d)',q['prediction']));assert q['correct']==(codes=={q['answer']})
            assert all(c['layer_calls']==s['generated_tokens']*7 and 0<=c['covered_layer_calls']<=c['layer_calls'] for c in s['coverage'])
            cases.append({'task':task,'sample':i,'prompt_tokens':f['prompt_tokens'],'answer':f['answer'],
                'full_correct':f['correct'],'fine_correct':s['correct'],'paired_lost_correct':f['correct'] and not s['correct'],
                'full_normal_stop':not f['hit_output_limit'],'fine_normal_stop':not s['hit_output_limit'],
                'full_generated_tokens':f['generated_tokens'],'fine_generated_tokens':s['generated_tokens'],
                'full_prediction':f['prediction'],'fine_prediction':s['prediction'],'fine_coverage':s['coverage'],'target_spans':s['target_spans']})
    full_correct=sum(c['full_correct'] for c in cases);fine_correct=sum(c['fine_correct'] for c in cases)
    quality_pass=full_correct==4 and not any(c['paired_lost_correct'] for c in cases) and all(c['fine_normal_stop'] for c in cases)
    speed_pass=all(t['median_speedup']>=1.10 and min(t['paired_speedups'])>1.05 and t['payload_fraction']<=.75 for t in timing)
    return {'audit':audit,'events_sha256':hashlib.sha256(raw).hexdigest(),'suite':started['suite'],'common_prefill':common,'timings':timing,'cases':cases,
        'assessment':{'full_correct':full_correct,'fine_correct':fine_correct,'questions':4,'quality_gate_pass':quality_pass,'speed_gate_pass':speed_pass,'both_pass':quality_pass and speed_pass},
        'limits':['Four questions, one shared near1M passage; no broad quality or official benchmark claim.','Actual quality prompt token counts reported; performance physically processes1048576 tokens.','First answer token shared after full question prefill; only decode is sparse.','Corpus token repetition is full real model processing, not KV replay.','GPU index storage uses only fine16 bounds; CPU construction/CPU checkpoints differ from smaller-context implementation but ranking is unchanged.','All decode update/selection/packing/H2D costs included; index upload, reset and full prefill excluded from decodeTPS.','Both controls retain the same GPU index. No GPU index snapshot.','Application KV byte payload, not PCIe bus counter.','Quality coverage instrumentation is not timed as a speed result.']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(summarize(a.run),ensure_ascii=False,indent=2)+'\n')
