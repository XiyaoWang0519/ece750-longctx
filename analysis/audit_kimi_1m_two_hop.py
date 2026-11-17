"""Offline audit of the frozen failed case; no model or tokenizer required.

Run from any directory. This does not reconstruct the tokenized passage or
rerun inference. The early generator capture reproduces synthetic facts only.
"""
import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/kimi-microbound-1m-20261023'
SNAP = BASE / 'snapshot'
RUN = BASE / 'evidence/20261023T075803Z-108173'


def main():
    verified = []
    for line in (RUN / 'source.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*')
        assert hashlib.sha256((SNAP / name).read_bytes()).hexdigest() == digest, name
        verified.append(name)
    events = [json.loads(line) for line in (RUN / 'events.jsonl').read_text().splitlines()]
    quality = [e for e in events if e['event'] == 'quality']
    protocol = runpy.run_path(str(SNAP / 'accuracy/kimi_protocol.py'))
    for row in quality:
        for key, value in protocol['score_code'](row['prediction'], row['answer']).items():
            assert row[key] == value
    failed = [e for e in quality if e['task'] == 'two_hop' and e['sample'] == 1]
    assert [e['policy'] for e in failed] == ['full', 'fine10']
    for field in ('generated_ids', 'prediction', 'answer', 'prompt_sha256', 'target_spans', 'stop_id'):
        assert failed[0][field] == failed[1][field], field

    # Capture locals at the first tokenizer call, after the frozen generator
    # has created/shuffled facts. No fake tokenization or fabricated token IDs.
    captured = {}
    class Captured(Exception):
        pass
    class CaptureTokenizer:
        def apply_chat_template(self, *args, **kwargs):
            captured.update(sys._getframe(1).f_locals)
            raise Captured
    suite = runpy.run_path(str(SNAP / 'bench/kimi_1m_suite.py'))
    try:
        suite['make_suite'](CaptureTokenizer(), [])
    except Captured:
        pass
    facts = {tag: text.strip() for text, tag in captured['facts']}
    assert len(facts) == 24
    assert len(set(captured['keys'] + captured['needle'])) == 16
    assert len(set(captured['people'])) == 8
    assert len(set(captured['codes'])) == 16
    row = failed[0]
    assert row['answer'] == captured['codes'][13] == '9203083'
    assert [s['text'] for s in row['target_spans']] == [facts['link', 5], facts['code', 5]]
    loaded = next(e for e in events if e['event'] == 'loaded')
    config = json.loads((ROOT / 'results/deltanet-model-screen-20261019/kimi-config.json').read_text())
    for row in failed:
        assert row['stop_id'] in loaded['stop_ids']
        assert row['stop_id'] == config['eos_token_id'] == 163586
        assert row['generated_tokens'] == len(row['generated_ids']) == 16
        assert not row['hit_output_limit']
        assert row['prompt_tokens'] + 256 <= suite['TOTAL']
        assert all(0 <= s['start'] < s['end_exclusive'] < suite['COMMON'] for s in row['target_spans'])
    print(json.dumps({
        'source_files_verified': len(verified), 'quality_rows_rescored': len(quality),
        'synthetic_facts_reproduced': len(facts),
        'question': 'Find the person assigned to KEY_FDLAURA, then their access code. Output only its seven digits.',
        'facts': [facts['link', 5], facts['code', 5]],
        'expected': failed[0]['answer'], 'actual_both': failed[0]['prediction'],
        'generated_tokens': 16, 'output_limit': 256, 'stop_id': 163586,
        'paired_tokens_identical': True,
        'quality_correct_by_policy': {p: sum(e['correct'] for e in quality if e['policy'] == p) for p in ('full', 'fine10')},
        'limitations': ['No tokenizer/corpus reconstruction or prompt hash recomputation.',
                        'No model execution; cannot isolate long-context retrieval, instruction following, numerical backend or recurrent-state effects.']
    }, indent=2))


if __name__ == '__main__':
    main()
