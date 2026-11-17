"""Reject incomplete or corrupted diagnostic evidence before reporting scores."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from analysis.summarize_kimi_twohop_short import summarize


class DiagnosticEvidenceTests(unittest.TestCase):
    def test_evidence_integrity(self):
        protocol = {'protocol': 'kimi-two-hop-short-diagnostic-v1', 'max_new_tokens': 256,
                    'backends': ['native', 'absorbed'], 'scope': 'test fixture',
                    'cases': [{'id': str(i), 'original_sample': i // 2, 'order': str(i % 2),
                               'answer': '9203083', 'prompt_ids': [1, 2], 'prompt_sha256': str(i)}
                              for i in range(4)]}
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'protocol.json'
            e = Path(directory) / 'events.jsonl'
            p.write_text(json.dumps(protocol))
            events = [{'event': 'started', 'protocol': protocol,
                       'protocol_sha256': hashlib.sha256(p.read_bytes()).hexdigest()},
                      {'event': 'loaded', 'stop_ids': [163586]}]
            for case in protocol['cases']:
                for backend in protocol['backends']:
                    events.append({'event': 'quality', 'case_id': case['id'], 'backend': backend,
                                   'prompt_sha256': case['prompt_sha256'], 'prompt_tokens': 2,
                                   'answer': '9203083', 'prediction': '9203083', 'correct': True,
                                   'strict_answer_only': True, 'distinct_codes': ['9203083'],
                                   'generated_ids': [10], 'generated_tokens': 1,
                                   'stop_id': 163586, 'hit_output_limit': False,
                                   'logit_trace': [{'step': 0, 'selected_id': 10},
                                                   {'step': 1, 'selected_id': 163586}]})
            events.append({'event': 'experiment_complete'})
            def check(rows):
                e.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                return summarize(e, p)
            self.assertEqual(check(events)['correct_by_backend'], {'native': 4, 'absorbed': 4})
            with self.assertRaises(AssertionError):
                check(events[:-1])
            with self.assertRaises(AssertionError):
                check(events[:3] + [events[2]] + events[4:])  # duplicate backend, missing pair
            for field, value in [('prediction', 'PERSON_SBASFXY'), ('generated_ids', [11]),
                                 ('prompt_sha256', 'wrong'), ('stop_id', 42)]:
                with self.subTest(field=field):
                    corrupt = copy.deepcopy(events)
                    corrupt[2][field] = value
                    with self.assertRaises(AssertionError):
                        check(corrupt)


if __name__ == '__main__':
    unittest.main()
