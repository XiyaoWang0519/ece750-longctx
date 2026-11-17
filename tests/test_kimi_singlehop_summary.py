import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from accuracy.kimi_singlehop_protocol import COMMON_SHA, ANCHOR_SHA, QUESTIONS, score
from analysis.summarize_kimi_1m_singlehop import ROOT, summarize


class SummaryTests(unittest.TestCase):
    def test_complete_evidence_and_rejection_of_corruption(self):
        old = [json.loads(s) for s in (ROOT / 'results/kimi-microbound-1m-20261023/evidence/20261023T075803Z-108173/events.jsonl').read_text().splitlines()]
        anchor = next(r for r in old if r['event'] == 'quality' and r['task'] == 'two_hop' and r['sample'] == 1 and r['policy'] == 'full')
        cases = [{'id': name, 'answer': answer, 'answer_type': kind, 'prompt_tokens': 1048091,
                  'prompt_sha256': ANCHOR_SHA if name.startswith('anchor') else name}
                 for name, _, answer, kind in QUESTIONS]
        protocol = {'protocol': 'kimi-1m-singlehop-v1', 'common_sha256': COMMON_SHA,
                    'cases': cases, 'policies': ['full', 'fine10']}
        with tempfile.TemporaryDirectory() as temporary:
            p, e = Path(temporary) / 'protocol.json', Path(temporary) / 'events.jsonl'
            p.write_text(json.dumps(protocol))
            events = [{'event': 'started', 'protocol': protocol, 'common_sha256': COMMON_SHA,
                       'protocol_sha256': hashlib.sha256(p.read_bytes()).hexdigest()},
                      {'event': 'loaded', 'stop_ids': [163585, 163586]},
                      {'event': 'common_prefill_complete', 'tokens': 1048064, 'seconds': 1, 'common_sha256': COMMON_SHA}]
            for case in cases:
                for policy in protocol['policies']:
                    is_anchor = case['id'].startswith('anchor')
                    ids = anchor['generated_ids'] if is_anchor else [8]
                    prediction = anchor['prediction'] if is_anchor else case['answer']
                    events.append({'event': 'quality', 'case_id': case['id'], 'policy': policy,
                        'prompt_tokens': case['prompt_tokens'], 'prompt_sha256': case['prompt_sha256'],
                        'common_sha256': COMMON_SHA, 'answer': case['answer'], 'answer_type': case['answer_type'],
                        'prediction': prediction, 'generated_ids': ids, 'generated_tokens': len(ids),
                        'stop_id': 163586, 'hit_output_limit': False,
                        'logit_trace': [{'step': i, 'selected_id': v} for i, v in enumerate(ids + [163586])],
                        **score(prediction, case['answer'], case['answer_type'])})
            events.append({'event': 'experiment_complete', 'quality_rows': 8})
            def check(data):
                e.write_text(''.join(json.dumps(r) + '\n' for r in data))
                return summarize(e, p)
            self.assertEqual(check(events)['diagnosis'], 'both_single_hops_succeed_but_original_two_hop_fails')
            with self.assertRaises(AssertionError):
                check(events[:-1])
            with self.assertRaises(AssertionError):
                check(events[:4] + [events[3]] + events[5:])
            for field, value in [('correct', True), ('common_sha256', 'wrong'), ('generated_ids', [1]), ('stop_id', 5)]:
                altered = copy.deepcopy(events)
                altered[3][field] = value
                with self.subTest(field=field), self.assertRaises(AssertionError):
                    check(altered)


if __name__ == '__main__':
    unittest.main()
