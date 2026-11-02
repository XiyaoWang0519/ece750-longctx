#!/usr/bin/env python3
"""Audit paired selective-transfer evidence; gate a conditional 1M confirmation."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def summarize(run):
    rows=[json.loads(x) for x in (run/'events.jsonl').read_text().splitlines() if x.strip()]
    started=next(x for x in rows if x['event']=='started')
    perf=[x for x in rows if x['event']=='performance'];quality=[x for x in rows if x['event']=='quality']
    confirmation=started['args'].get('confirm_1m',False)
    policies=['full','block'+str(int(started['args']['chosen_fraction']*100))] if confirmation else ['full','block50','block25','block10']
    lengths=[1048576] if confirmation else [32768,131072]
    repeats=started['args']['repeats'];samples=started['args']['samples']
    expected_p={(n,m,i,p) for n in lengths for m in ('teacher_forced','greedy') for i in range(repeats) for p in policies}
    actual_p={(x['context_budget'],x['mode'],x['repeat'],x['policy']) for x in perf}
    expected_q=set() if confirmation else {(n,t,i,p) for n in lengths for t in ('needle','two_hop') for i in range(samples) for p in policies}
    actual_q={(x['context_budget'],x['task'],x['sample'],x['policy']) for x in quality}
    complete=(run/'status').read_text().strip()=='COMPLETE' and rows[-1]['event']=='experiment_complete'
    audit={'status_complete':complete,'performance_rows':len(perf),'expected_performance_rows':len(expected_p),
           'quality_rows':len(quality),'expected_quality_rows':len(expected_q),
           'all_cells_present':actual_p==expected_p and actual_q==expected_q,
           'no_duplicates':len(actual_p)==len(perf) and len(actual_q)==len(quality)}
    performance=[];by_p={(x['context_budget'],x['mode'],x['repeat'],x['policy']):x for x in perf}
    for n in lengths:
        for mode in ('teacher_forced','greedy'):
            for policy in policies[1:]:
                pairs=[(by_p[n,mode,i,'full'],by_p[n,mode,i,policy]) for i in range(repeats)
                       if (n,mode,i,'full') in by_p and (n,mode,i,policy) in by_p]
                for full,selected in pairs:assert full['prefix_sha256']==selected['prefix_sha256']
                if not pairs:continue
                ratios=[s['tokens_per_second']/f['tokens_per_second'] for f,s in pairs]
                traffic=[s['traffic']['kv_h2d_bytes']/s['traffic']['full_kv_h2d_bytes'] for f,s in pairs]
                performance.append({'context_budget':n,'mode':mode,'policy':policy,'paired_repeats':len(pairs),
                                    'speedup_each':ratios,'median_speedup':statistics.median(ratios),
                                    'full_median_ms':statistics.median(f['latency_ms']['mean'] for f,s in pairs),
                                    'selected_median_ms':statistics.median(s['latency_ms']['mean'] for f,s in pairs),
                                    'mean_kv_h2d_payload_fraction':statistics.mean(traffic),
                                    'max_index_bytes':max(s['index_bytes'] for f,s in pairs)})
    quality_report=[];by_q={(x['context_budget'],x['task'],x['sample'],x['policy']):x for x in quality}
    for n in lengths:
        for task in ('needle','two_hop'):
            for policy in policies:
                pairs=[(by_q[n,task,i,'full'],by_q[n,task,i,policy]) for i in range(samples)
                       if (n,task,i,'full') in by_q and (n,task,i,policy) in by_q]
                if not pairs:continue
                for f,s in pairs:
                    assert f['prompt_sha256']==s['prompt_sha256']
                    assert not s['selector_uses_answer'] and not s['full_scan_oracle']
                    assert len(s['generated_ids'])==s['generated_tokens']
                    if s['stop_id'] is not None:assert s['stop_id'] in next(x for x in rows if x['event']=='loaded')['stop_ids']
                quality_report.append({'context_budget':n,'task':task,'policy':policy,'paired_samples':len(pairs),
                    'full_correct':sum(f['correct'] for f,s in pairs),'correct':sum(s['correct'] for f,s in pairs),
                    'strict_answer_only':sum(s['strict_answer_only'] for f,s in pairs),
                    'lost_full_correct':sum(f['correct'] and not s['correct'] for f,s in pairs),
                    'hit_output_limit':sum(s['hit_output_limit'] for f,s in pairs),
                    'all_stops_valid':all(s['stop_id'] is not None for f,s in pairs)})
    candidates=[]
    for policy in policies[1:]:
        speed=[x for x in performance if x['policy']==policy and x['context_budget']==131072]
        q=[x for x in quality_report if x['policy']==policy]
        reasons=[]
        if not all(audit[k] for k in ('status_complete','all_cells_present','no_duplicates')):reasons.append('incomplete evidence')
        if len(speed)!=2 or any(x['paired_repeats']!=repeats or x['median_speedup']<1.10 or min(x['speedup_each'])<=1.05 for x in speed):
            reasons.append('128K speedup not >=10% median and >5% every pair in both timing modes')
        if speed and any(x['mean_kv_h2d_payload_fraction']>.75 for x in speed):reasons.append('KV payload saving below25%')
        if len(q)!=4 or any(x['paired_samples']!=samples or x['full_correct']/samples<.8 for x in q):reasons.append('full quality baseline too weak or missing')
        if any(x['lost_full_correct'] or x['correct']<x['full_correct'] or not x['all_stops_valid'] for x in q):
            reasons.append('paired answer loss or invalid/capped termination')
        candidates.append({'policy':policy,'pass':not reasons,'reasons':reasons,
                           'median_128k_greedy_speedup':next((x['median_speedup'] for x in speed if x['mode']=='greedy'),None)})
    passing=[x for x in candidates if x['pass']]
    winner=max(passing,key=lambda x:x['median_128k_greedy_speedup'])['policy'] if passing else None
    return {'audit':audit,'events_sha256':hashlib.sha256((run/'events.jsonl').read_bytes()).hexdigest(),
            'confirmation_1m':confirmation,'performance':performance,'quality':quality_report,
            'conditional_1m_gate':{'pass':winner is not None,'winner':winner,'candidates':candidates,
                                   'requires_external_source_hash_verification':True},
            'limitations':['Synthetic48-question pilot, not official RULER or broad quality equivalence.',
                           'Shared complete prefill; only decode uses selection, first answer token shared.',
                           'Byte counts are actual application KV copy payload, not physical PCIe counters.',
                           'Bounding-box selection heuristic is a feasibility baseline, not a novelty claim.',
                           'Reported speed includes index selection/update, index D2H, CPU packing and H2D.',
                           '1M gate requires good128K speed and both-length quality;32K speed is reported without a mandatory gain.']}


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();args.output.write_text(json.dumps(summarize(args.run),ensure_ascii=False,indent=2)+'\n')
