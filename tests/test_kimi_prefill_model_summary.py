import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from analysis.summarize_kimi_prefill_model import summarize


class SummaryTests(unittest.TestCase):
    def test_success_gate_stop_and_corrupt_evidence(self):
        case = {'id': 'fixture', 'context_budget': 16384, 'task': 'needle', 'answer': '1234567',
                'prompt_tokens': 15000, 'prompt_sha256': 'fixture-hash', 'repeats': 1}
        protocol = {'protocol': 'kimi-prefill-model-validation-v1', 'cases': [case], 'stages': [16384],
                    'backends': ['reference', 'flash_tiled'], 'teacher_forced_ids': list(range(8)),
                    'max_new_tokens': 256, 'gates': {'relative_logit_l2_max': .05},
                    'expected_rows': 2, 'scope': 'Test fixture, no real inference.'}
        with tempfile.TemporaryDirectory() as directory:
            p, e = Path(directory)/'protocol.json', Path(directory)/'events.jsonl'
            p.write_text(json.dumps(protocol))
            rows = [{'event': 'started', 'protocol': protocol, 'protocol_sha256': hashlib.sha256(p.read_bytes()).hexdigest()},
                    {'event': 'loaded', 'stop_ids': [163586]}]
            for backend in protocol['backends']:
                rows.append({'event': 'quality', **{k: v for k, v in case.items() if k not in ('id', 'repeats')},
                    'case_id': 'fixture', 'repeat': 0, 'backend': backend, 'prefill_seconds': 1,
                    'generated_ids': [10], 'generated_tokens': 1, 'prediction': '1234567',
                    'correct': True, 'strict_answer_only': True, 'distinct_codes': ['1234567'],
                    'stop_id': 163586, 'hit_output_limit': False, 'teacher_top1_ids': [10]*9,
                    'prefill_counters': {'flash_tiles': 1},
                    **{k: {'peak_allocated_bytes': 100} for k in ('prefill_memory', 'setup_memory', 'decode_memory')}})
            rows += [{'event': 'pair_complete', 'case_id': 'fixture', 'context_budget': 16384, 'repeat': 0,
                      'relative_logit_l2_per_step': [.001]*9, 'gate_pass': True, 'gate_failures': [],
                      'generated_ids_identical': True, 'prefill_speedup': 1},
                     {'event': 'stage_passed', 'context_budget': 16384}, {'event': 'experiment_complete'}]
            def check(data):
                e.write_text(''.join(json.dumps(r)+'\n' for r in data))
                return summarize(e, p)
            self.assertEqual(check(rows)['status'], 'COMPLETE')
            with self.assertRaises(AssertionError):
                check(rows[:-1])
            for field, value in [('correct', False), ('generated_tokens', 2), ('prefill_seconds', -1)]:
                corrupt = copy.deepcopy(rows); corrupt[2][field] = value
                with self.subTest(field=field), self.assertRaises(AssertionError):
                    check(corrupt)
            stopped = copy.deepcopy(rows[:5])
            stopped[3].update(prediction='unknown', correct=False, strict_answer_only=False, distinct_codes=[])
            stopped[4].update(gate_pass=False, gate_failures=['candidate_answer_failed'])
            stopped.append({'event': 'validation_stopped', 'reasons': ['candidate_answer_failed'], 'completed_pairs': 1})
            self.assertEqual(check(stopped)['status'], 'STOPPED_GATE')


if __name__ == '__main__':
    unittest.main()
