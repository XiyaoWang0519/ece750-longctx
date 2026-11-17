"""Validate full-model paired prefill evidence, including deliberate gate stops."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accuracy.kimi_protocol import score_code
from bench.kimi_prefill_model_validation import pair_gate


def summarize(events_path, protocol_path):
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    protocol = json.loads(protocol_path.read_text())
    assert events[-1]['event'] in ('experiment_complete', 'validation_stopped'), 'Incomplete validation'
    start = next(e for e in events if e['event'] == 'started')
    assert start['protocol'] == protocol
    assert start['protocol_sha256'] == hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    assert protocol['protocol'] == 'kimi-prefill-model-validation-v1'
    stops = next(e for e in events if e['event'] == 'loaded')['stop_ids']
    cases = {c['id']: c for c in protocol['cases']}
    expected_pairs = {(c['id'], repeat) for c in protocol['cases'] for repeat in range(c['repeats'])}
    rows = [e for e in events if e['event'] == 'quality']
    pairs = [e for e in events if e['event'] == 'pair_complete']
    actual_pairs = {(e['case_id'], e['repeat']) for e in pairs}
    assert len(pairs) == len(actual_pairs) and actual_pairs <= expected_pairs
    assert len(rows) == 2*len(pairs)
    assert {(r['case_id'], r['repeat'], r['backend']) for r in rows} == {
        (case, repeat, backend) for case, repeat in actual_pairs for backend in protocol['backends']}
    for r in rows:
        c = cases[r['case_id']]
        for field in ('context_budget', 'task', 'answer', 'prompt_tokens', 'prompt_sha256'):
            assert r[field] == c[field]
        assert r['generated_tokens'] == len(r['generated_ids'])
        assert len(r['teacher_top1_ids']) == len(protocol['teacher_forced_ids']) + 1
        assert math.isfinite(r['prefill_seconds']) and r['prefill_seconds'] > 0
        assert r['prompt_tokens'] + protocol['max_new_tokens'] <= r['context_budget']
        for field, value in score_code(r['prediction'], c['answer']).items():
            assert r[field] == value
        if r['stop_id'] is not None:
            assert r['stop_id'] in stops and not r['hit_output_limit']
        else:
            assert r['hit_output_limit'] and r['generated_tokens'] == protocol['max_new_tokens']
        if r['backend'] == 'flash_tiled':
            assert r['prefill_counters']['flash_tiles'] > 0
    for pair in pairs:
        matched = {r['backend']: r for r in rows if (r['case_id'], r['repeat']) == (pair['case_id'], pair['repeat'])}
        a, b = matched['reference'], matched['flash_tiled']
        assert len(pair['relative_logit_l2_per_step']) == len(protocol['teacher_forced_ids']) + 1
        reasons = pair_gate(a, b, max(pair['relative_logit_l2_per_step']), protocol['gates']['relative_logit_l2_max'])
        assert pair['gate_failures'] == reasons and pair['gate_pass'] == (not reasons)
        assert pair['generated_ids_identical'] == (a['generated_ids'] == b['generated_ids'])
        assert math.isclose(pair['prefill_speedup'], a['prefill_seconds']/b['prefill_seconds'], rel_tol=1e-12)
    passed = [e['context_budget'] for e in events if e['event'] == 'stage_passed']
    for length in passed:
        required = {(c['id'], repeat) for c in cases.values() if c['context_budget'] == length for repeat in range(c['repeats'])}
        assert required <= actual_pairs
        assert all(e['gate_pass'] for e in pairs if e['context_budget'] == length)
    complete = events[-1]['event'] == 'experiment_complete'
    if complete:
        assert actual_pairs == expected_pairs and len(rows) == protocol['expected_rows']
        assert passed == protocol['stages'] and all(p['gate_pass'] for p in pairs)
    else:
        assert pairs and not pairs[-1]['gate_pass']
        assert events[-1]['reasons'] == pairs[-1]['gate_failures']
        assert events[-1]['completed_pairs'] == len(pairs)
    timing = {}
    for length in protocol['stages']:
        ids = {c['id'] for c in cases.values() if c['context_budget'] == length and c['task'] == 'needle' and c['repeats'] == 3}
        selected = [p for p in pairs if p['case_id'] in ids]
        if len(selected) == 3:
            timing[str(length)] = {'paired_speedups': [p['prefill_speedup'] for p in selected],
                'median_paired_speedup': statistics.median(p['prefill_speedup'] for p in selected),
                'median_prefill_seconds': {b: statistics.median(r['prefill_seconds'] for r in rows if r['case_id'] in ids and r['backend'] == b)
                                           for b in protocol['backends']}}
    return {'status': 'COMPLETE' if complete else 'STOPPED_GATE', 'quality_rows_validated': len(rows),
            'pairs_validated': len(pairs), 'stages_passed': passed, 'timing': timing,
            'gate_stop': None if complete else events[-1],
            'max_per_step_relative_logit_l2': max(max(p['relative_logit_l2_per_step']) for p in pairs),
            'unique_context_cases': len({r['case_id'] for r in rows}),
            'unique_correct_by_backend': {b: sum(all(r['correct'] for r in rows if r['case_id']==c and r['backend']==b)
                for c in {r['case_id'] for r in rows}) for b in protocol['backends']},
            'peak_allocated_bytes': {b: max(r[phase]['peak_allocated_bytes'] for r in rows if r['backend']==b
                for phase in ('prefill_memory','setup_memory','decode_memory')) for b in protocol['backends']},
            'pairs': pairs, 'results': rows, 'real_1M_validated': False,
            'limitations': [protocol['scope'], 'Same full-history absorbed decode; fine10 output quality not compared.',
                            'Logit comparison uses the prompt-final position and eight identical teacher-forced inputs; metrics are not a proof of general quality preservation.',
                            'Full logit tensors are hashed but not archived; raw predictions, top1 IDs and computed numerical diagnostics are retained.']}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = summarize(args.events, args.protocol)
    with args.output.open('x') as f:
        f.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('pairs', 'results')}, indent=2))
