#!/usr/bin/env python3
"""Summarize paired Kimi validation evidence without inventing selective TPS."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def summarize(run):
    rows = [json.loads(x) for x in (run / 'events.jsonl').read_text().splitlines() if x.strip()]
    performance = defaultdict(dict)
    quality = defaultdict(list)
    components = []
    logits = []
    for row in rows:
        if row['event'] == 'baseline_decode':
            performance[row['total_tokens']][row['backend']] = row
        elif row['event'] == 'quality_sample':
            quality[(row['target_tokens'], row['task'])].append(row)
        elif row['event'] == 'absorbed_component':
            components.append(row)
        elif row['event'] == 'baseline_logits':
            logits.append(row)
    speed = []
    for length, pair in sorted(performance.items()):
        if set(pair) != {'expanded', 'absorbed'}:
            continue
        a, b = pair['expanded'], pair['absorbed']
        assert a['input_sha256'] == b['input_sha256']
        speed.append({'tokens': length, 'expanded_ms': a['latency_ms']['mean'],
                      'absorbed_ms': b['latency_ms']['mean'],
                      'speedup': a['latency_ms']['mean'] / b['latency_ms']['mean'],
                      'scope': b['scope'], 'absorbed_memory': b['memory']})
    scores = []
    for (length, task), samples in sorted(quality.items()):
        grouped = defaultdict(dict)
        expanded = {}
        for row in samples:
            if row.get('backend') == 'expanded':
                assert row['sample'] not in expanded
                expanded[row['sample']] = row
                continue
            assert row['fraction'] not in grouped[row['sample']], 'Duplicate policy/sample'
            grouped[row['sample']][row['fraction']] = row
        for fraction in (1., .5, .25, .1):
            paired = [x for x in grouped.values() if fraction in x and 1. in x]
            if not paired:
                continue
            for pair in paired:
                assert pair[fraction]['prompt_sha256'] == pair[1.]['prompt_sha256']
            stats = [s for p in paired for s in p[fraction]['selected_stats']]
            scores.append({'tokens': length, 'task': task, 'per_head_fraction': fraction,
                           'paired_samples': len(paired),
                           'correct': sum(p[fraction]['correct'] for p in paired),
                           'hit_output_limit': sum(p[fraction].get('hit_output_limit', False) for p in paired),
                           'full_correct': sum(p[1.]['correct'] for p in paired),
                           'lost_full_correct': sum(p[1.]['correct'] and not p[fraction]['correct'] for p in paired),
                           'recovered_full_incorrect': sum(not p[1.]['correct'] and p[fraction]['correct'] for p in paired),
                           'mean_union_fraction': statistics.mean(s['selected_union_tokens']/s['history_tokens'] for s in stats) if stats else 1.,
                           'min_union_fraction': min((s['selected_union_tokens']/s['history_tokens'] for s in stats), default=1.),
                           'max_union_fraction': max((s['selected_union_tokens']/s['history_tokens'] for s in stats), default=1.),
                           'mean_retained_mass': statistics.mean(s['retained_mass_mean'] for s in stats) if stats else 1.,
                           'min_retained_mass': min((s['retained_mass_min'] for s in stats), default=1.)})
        parity = [i for i in expanded if i in grouped and 1. in grouped[i]]
        if parity:
            for i in parity:
                assert expanded[i]['prompt_sha256'] == grouped[i][1.]['prompt_sha256']
            scores.append({'tokens': length, 'task': task, 'comparison': 'expanded_full_vs_absorbed_full',
                           'paired_samples': len(parity), 'expanded_correct': sum(expanded[i]['correct'] for i in parity),
                           'absorbed_correct': sum(grouped[i][1.]['correct'] for i in parity),
                           'lost_expanded_correct': sum(expanded[i]['correct'] and not grouped[i][1.]['correct'] for i in parity)})
    quality_rows = [x for samples in quality.values() for x in samples]
    limit_rows = [x for x in quality_rows if x.get('hit_output_limit')]
    return {'status': (run/'status').read_text().strip(),
            'scoring': 'Target seven-digit answer occurs anywhere in bounded decoded output; not strict answer-only accuracy.',
            'output_limit_audit': {'reported_rows': sum('hit_output_limit' in x for x in quality_rows),
                                   'hit_output_limit_rows': len(limit_rows),
                                   'all_outputs_hit_limit': bool(quality_rows) and len(limit_rows) == len(quality_rows),
                                   'quality_preservation_established': False,
                                   'note': 'All-cap runs require a stop-token audit. Saved outputs omit special tokens and raw generated IDs are unavailable; answer presence remains inspectable but termination and useful-answer access statistics cannot be reconstructed exactly.' if limit_rows else 'No recorded cap flags; small synthetic sample still does not establish preservation.'},
            'quality_sample_rows': sum(len(x) for x in quality.values()),
            'quality_groups': [{'tokens': length, 'task': task,
                                'samples': sorted({x['sample'] for x in samples}),
                                'rows': len(samples)} for (length,task),samples in sorted(quality.items())],
            'complete_event': any(x['event'] == 'validation_complete' for x in rows),
            'events_sha256': hashlib.sha256((run/'events.jsonl').read_bytes()).hexdigest(),
            'components': components, 'teacher_forced_performance': speed,
            'paired_logits': logits, 'synthetic_decode_quality': scores,
            'limitations': ['Synthetic pilot is not official RULER or 1M task accuracy.',
                            'Selection begins only after identical complete prefill; first generated token is shared.',
                            'Top-k scans full history and does not establish deployable selective throughput.',
                            'Per-head selected fractions do not equal unique latent transfer fractions.',
                            'Selection statistics span the entire generated interval, potentially including tokens after a chat stop marker; they are not measured H2D savings.',
                            'Teacher-forced timings exclude token selection and logits copies; compare only the paired paths.',
                            'Reported CUDA peak memory is cumulative across prior stages, not isolated per backend.',
                            'Weight absorption changes BF16 rounding; it is not bitwise identical to expanded BF16 KV.']}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.write_text(json.dumps(summarize(args.run), ensure_ascii=False, indent=2)+'\n')
