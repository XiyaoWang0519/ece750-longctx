"""Validate a completed short diagnostic and summarize paired outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parents[1]


def summarize(events_path, protocol_path):
    protocol = json.loads(protocol_path.read_text())
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert events[-1]['event'] == 'experiment_complete', 'Incomplete run'
    started = next(e for e in events if e['event'] == 'started')
    assert started['protocol_sha256'] == hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    assert started['protocol'] == protocol
    stops = next(e for e in events if e['event'] == 'loaded')['stop_ids']
    rows = [e for e in events if e['event'] == 'quality']
    expected = {(c['id'], b) for c in protocol['cases'] for b in protocol['backends']}
    assert len(rows) == len(expected) == 8
    assert {(r['case_id'], r['backend']) for r in rows} == expected
    score = runpy.run_path(str(ROOT / 'results/kimi-microbound-1m-20261023/snapshot/accuracy/kimi_protocol.py'))['score_code']
    pairs = []
    for case in protocol['cases']:
        pair = {r['backend']: r for r in rows if r['case_id'] == case['id']}
        for row in pair.values():
            assert row['prompt_sha256'] == case['prompt_sha256']
            assert row['answer'] == case['answer']
            assert row['prompt_tokens'] == len(case['prompt_ids'])
            assert row['generated_tokens'] == len(row['generated_ids'])
            for key, value in score(row['prediction'], case['answer']).items():
                assert row[key] == value
            trace = row['logit_trace']
            assert [x['step'] for x in trace] == list(range(len(trace)))
            if row['stop_id'] is not None:
                assert row['stop_id'] in stops and not row['hit_output_limit']
                assert trace[-1]['selected_id'] == row['stop_id']
                assert [x['selected_id'] for x in trace[:-1]] == row['generated_ids']
            else:
                assert row['hit_output_limit'] and len(trace) == protocol['max_new_tokens']
                assert [x['selected_id'] for x in trace] == row['generated_ids']
        pairs.append({'case_id': case['id'], 'original_sample': case['original_sample'], 'order': case['order'],
                      'answer': case['answer'],
                      'identical_generated_ids': pair['native']['generated_ids'] == pair['absorbed']['generated_ids'],
                      'results': {b: {k: r[k] for k in ('prediction', 'correct', 'strict_answer_only',
                                                       'generated_tokens', 'stop_id', 'hit_output_limit')}
                                  for b, r in pair.items()}})
    return {'protocol': protocol['protocol'], 'rows_validated': len(rows), 'pairs': pairs,
            'correct_by_backend': {b: sum(r['correct'] for r in rows if r['backend'] == b) for b in protocol['backends']},
            'scope': protocol['scope'], 'real_1M_quality': False}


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
