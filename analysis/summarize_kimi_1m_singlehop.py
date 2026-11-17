"""Fail-closed summary of the original-passage single-hop diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from accuracy.kimi_singlehop_protocol import COMMON_SHA, ANCHOR_SHA, score, diagnose


def summarize(events_path, protocol_path):
    protocol = json.loads(protocol_path.read_text())
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert events[-1]['event'] == 'experiment_complete', 'Run incomplete'
    assert events[-1]['quality_rows'] == 8
    start = next(e for e in events if e['event'] == 'started')
    assert start['protocol'] == protocol
    assert start['protocol_sha256'] == hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    assert protocol['protocol'] == 'kimi-1m-singlehop-v1'
    assert start['common_sha256'] == protocol['common_sha256'] == COMMON_SHA
    prefill = next(e for e in events if e['event'] == 'common_prefill_complete')
    assert prefill['tokens'] == 1048064 and prefill['common_sha256'] == COMMON_SHA
    stops = next(e for e in events if e['event'] == 'loaded')['stop_ids']
    rows = [e for e in events if e['event'] == 'quality']
    expected = {(c['id'], p) for c in protocol['cases'] for p in protocol['policies']}
    assert len(rows) == len(expected) == 8
    assert {(r['case_id'], r['policy']) for r in rows} == expected
    cases = {c['id']: c for c in protocol['cases']}
    for row in rows:
        case = cases[row['case_id']]
        assert row['common_sha256'] == COMMON_SHA
        assert row['prompt_sha256'] == case['prompt_sha256']
        assert row['prompt_tokens'] == case['prompt_tokens']
        assert row['answer'] == case['answer'] and row['answer_type'] == case['answer_type']
        assert row['prompt_tokens'] + 256 <= 1048576
        assert row['generated_tokens'] == len(row['generated_ids'])
        if row['case_id'].startswith('anchor'):
            assert row['prompt_sha256'] == ANCHOR_SHA
        for field, value in score(row['prediction'], case['answer'], case['answer_type']).items():
            assert row[field] == value
        trace = row['logit_trace']
        assert [r['step'] for r in trace] == list(range(len(trace)))
        if row['stop_id'] is not None:
            assert row['stop_id'] in stops and not row['hit_output_limit']
            assert trace[-1]['selected_id'] == row['stop_id']
            assert [r['selected_id'] for r in trace[:-1]] == row['generated_ids']
        else:
            assert row['hit_output_limit'] and len(trace) == 256
            assert [r['selected_id'] for r in trace] == row['generated_ids']
    old_path = ROOT / 'results/kimi-microbound-1m-20261023/evidence/20261023T075803Z-108173/events.jsonl'
    old = [json.loads(line) for line in old_path.read_text().splitlines()]
    original = next(r for r in old if r['event'] == 'quality' and r['task'] == 'two_hop' and r['sample'] == 1 and r['policy'] == 'full')
    full = {r['case_id']: r for r in rows if r['policy'] == 'full'}
    verdict = diagnose(full, original['generated_ids'])
    return {'status': 'COMPLETE', 'protocol': protocol['protocol'], 'rows_validated': 8,
            'diagnosis': verdict, 'prefill_seconds': prefill['seconds'], 'independent_passages': 1,
            'original_anchor_prediction': original['prediction'],
            'results': [{k: r[k] for k in ('case_id', 'policy', 'prediction', 'answer', 'correct',
                        'strict_answer_only', 'generated_tokens', 'stop_id', 'hit_output_limit', 'prompt_sha256')}
                        for r in rows],
            'anchor_repeat_identical': {p: all(
                next(r for r in rows if r['case_id'] == 'anchor_before' and r['policy'] == p)[field] ==
                next(r for r in rows if r['case_id'] == 'anchor_after' and r['policy'] == p)[field]
                for field in ('generated_ids', 'stop_id')) for p in protocol['policies']},
            'limitations': ['One fixed original passage; question wording interventions, not a broad benchmark.',
                            'Shared complete prefill and first-token logits across full/fine10.',
                            'Single-hop success supports a composition/instruction issue but does not isolate its numerical or architectural cause.',
                            'Original four-question quality gate is not replaced by this diagnostic.']}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = summarize(args.events, args.protocol)
    with args.output.open('x') as f:
        f.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
