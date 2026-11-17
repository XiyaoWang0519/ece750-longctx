import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis import kimi_expanded_simulator as frozen
from analysis.kimi_partial_independent_report import path_metrics, coverage_and_decisions


class PartialIndependentReportTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(name='a', fraction=1.0)
        self.plan = dict(workloads={'held': 100}, configs_by_threads={'4': [self.config]}, steps=2, repeats=2)

    def row(self, name='a', measured=10, predicted=10):
        return dict(workload='held', n=100, threads=4, config=dict(name=name, fraction=1.0),
                    measured_p50=measured, predicted_p50=predicted)

    def test_original_evaluator_metric_parity_pass_and_fail(self):
        # The original evaluator remains the oracle, including nonuniform repeats.
        for prediction_values in ((10, 12), (4, 5), (40, 50)):
            pp = [dict(workload='held', n=100, threads=4, config=self.config,
                       family='family', samples=[9, 11], p50=10, prediction=prediction_values),
                  dict(workload='held', n=100, threads=4, config=self.config,
                       family='family', samples=[10, 12], p50=11, prediction=prediction_values)]
            start = dict(args=dict(dataset='holdout', steps=2, repeats=2, threads=4), predictor_sha256='same')
            rows = [start] + [dict(event='trajectory', workload='held', n=100, config=self.config,
                                  samples=[{}, {}], total_ms=x) for x in (19, 23)]
            start['event'] = 'start'
            model = dict(source_sha256={n:'same' for n in frozen.SOURCES}, benchmark_sha256='same',
                         kernel_sha256={}, hardware={}, runtime_by_threads={'4':{}},
                         validation_plan=self.plan, models={'family':{}})
            with tempfile.TemporaryDirectory() as tmp:
                predictor = Path(tmp)/'model.json'
                predictor.write_text(json.dumps(model))
                with patch.object(frozen, 'sha', return_value='same'), \
                     patch.object(frozen, 'read', return_value=rows), \
                     patch.object(frozen, 'fingerprint', return_value={}), \
                     patch.object(frozen, 'hardware_signature', return_value={}), \
                     patch.object(frozen, 'runtime_signature', return_value={}), \
                     patch.object(frozen, 'points', return_value=pp), \
                     patch.object(frozen, 'prediction', side_effect=lambda m,p:p['prediction']):
                    expected = frozen.evaluate([Path(tmp)/'measure.jsonl'], predictor)['paths'][0]
                actual = path_metrics(pp, [19, 23])
                for key in ('measured_p50', 'predicted_p50', 'measured_p95', 'predicted_p95',
                            'p50_error', 'p95_error', 'total_error', 'step_pass_fraction', 'passed'):
                    self.assertEqual(actual[key], expected[key], key)

    def test_incomplete_group_cannot_be_reported_as_passed(self):
        self.plan['configs_by_threads']['4'].append(dict(name='b', fraction=1.0))
        coverage, decisions = coverage_and_decisions([self.row()], self.plan)
        self.assertEqual(coverage['missing_paths'], [['held', 4, 'b']])
        self.assertEqual(decisions[0]['status'], 'pending_incomplete_candidates')
        self.assertNotIn('passed', decisions[0])
        self.assertNotIn('regret', decisions[0])

    def test_complete_group_exposes_wrong_choice(self):
        self.plan['configs_by_threads']['4'].append(dict(name='b', fraction=1.0))
        coverage, decisions = coverage_and_decisions([self.row(measured=20, predicted=9), self.row('b')], self.plan)
        self.assertEqual(coverage['missing_paths'], [])
        self.assertEqual(decisions[0]['regret'], 1)
        self.assertFalse(decisions[0]['passed'])

    def test_duplicate_and_changed_config_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            coverage_and_decisions([self.row(), self.row()], self.plan)
        changed = self.row();changed['config']['fraction'] = .5
        with self.assertRaisesRegex(ValueError, 'config-changed'):
            coverage_and_decisions([changed], self.plan)


if __name__ == '__main__':
    unittest.main()
