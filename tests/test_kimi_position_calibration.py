import copy
import json
import statistics
import unittest
from pathlib import Path

from analysis.kimi_workload_simulator import TrainingModels

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / 'results/kimi-position-correction-v1'


class PositionCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.bundle = json.loads((ARTIFACT / 'models.json').read_text())
        self.spec = json.loads((ARTIFACT / 'scenario.json').read_text())['requests'][0]['decode']

    def test_full_path_uses_measured_geometry_and_centered_cost(self):
        models = TrainingModels(self.bundle, ROOT)
        operations, _, _ = models.decode_operations(self.spec)
        self.assertEqual(len(operations), 32)
        self.assertEqual(operations[-1].details['context_tokens'], 2**20)
        deltas = models.position_ms[1]
        self.assertAlmostEqual(statistics.median(deltas[:16]), 0)
        self.assertAlmostEqual(operations[29].details['cpu_position_adjustment_ms'], deltas[29])
        self.assertGreater(operations[29].p50_ms, operations[22].p50_ms)
        self.assertEqual(models.inputs, {})

    def test_outside_calibration_and_modified_profile_rejected(self):
        models = TrainingModels(self.bundle, ROOT)
        for change in ({'threads': 4}, {'steps': 33}, {'full_history_tokens': 4096},
                       {'config_name': 'absorbed-full'}):
            with self.assertRaises(ValueError):
                models.decode_operations({**self.spec, **change})
        bundle = copy.deepcopy(self.bundle)
        bundle['position_calibration']['sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            TrainingModels(bundle, ROOT)
        del bundle['position_calibration']
        with self.assertRaises(ValueError):
            TrainingModels(bundle, ROOT).decode_operations(self.spec)
