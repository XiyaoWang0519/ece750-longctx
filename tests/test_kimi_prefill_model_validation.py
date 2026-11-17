import unittest

from bench.kimi_prefill_model_validation import pair_gate


class GateTests(unittest.TestCase):
    def test_baseline_failure_is_not_candidate_regression(self):
        good = {'correct': True, 'hit_output_limit': False}
        bad = {'correct': False, 'hit_output_limit': False}
        self.assertEqual(pair_gate(bad, good, .001), ['reference_answer_failed'])
        self.assertEqual(pair_gate(good, bad, .001), ['candidate_answer_failed'])

    def test_truncation_and_large_drift_stop_escalation(self):
        good = {'correct': True, 'hit_output_limit': False}
        capped = {'correct': True, 'hit_output_limit': True}
        self.assertEqual(pair_gate(good, good, .01), [])
        self.assertEqual(pair_gate(good, capped, .06), ['output_limit', 'logit_drift_exceeds_gate'])
        self.assertEqual(pair_gate(good, good, float('nan')), ['nonfinite_logit_comparison'])


if __name__ == '__main__':
    unittest.main()
