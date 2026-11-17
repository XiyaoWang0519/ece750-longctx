import unittest
import torch
from bench.kimi_prefill_drift import compare_logits

class DriftMetricsTests(unittest.TestCase):
    def test_common_shift_does_not_change_distribution(self):
        ref = torch.tensor([[1., 2., 4.]], dtype=torch.float64)
        stats = compare_logits(ref, ref + 10.)
        self.assertGreater(stats['raw_relative_l2'][0], 1.)
        self.assertEqual(stats['centered_relative_l2'], [0.])
        self.assertAlmostEqual(stats['total_variation'][0], 0.)
        self.assertAlmostEqual(stats['offset_error_fraction'][0], 1.)
    def test_rank_change_is_visible(self):
        stats = compare_logits(torch.tensor([[1., 3., 2.]]), torch.tensor([[4., 1., 2.]]))
        self.assertEqual(stats['top1_agreement'], [False])
        self.assertGreater(stats['total_variation'][0], .5)
    def test_repeat_equality(self):
        ref = torch.tensor([[1., 2., 3.]])
        self.assertTrue(compare_logits(ref, ref)['exact_equal'])

if __name__ == '__main__':
    unittest.main()
