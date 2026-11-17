import unittest

import torch

from bench.kimi_split_profile import parser, selected_positions, validate_args
from analysis.kimi_split_cost import interpolate, summarize


class ProfileTests(unittest.TestCase):
    def test_selection_exact_and_nonoverlapping_partial_blocks(self):
        for length, block, fraction in [(37, 16, .3), (11, 64, 1.), (32, 3, .1)]:
            positions = selected_positions(length, block, fraction, 12)
            self.assertEqual(len(positions), int(__import__('math').ceil(length*fraction)))
            self.assertEqual(len(positions), len(set(positions.tolist())))
            self.assertTrue(bool(((positions >= 0) & (positions < length)).all()))
            torch.testing.assert_close(positions, selected_positions(length, block, fraction, 12))
        torch.testing.assert_close(selected_positions(37, 16, 1., 12), torch.arange(37))

    def test_refuses_1m_overlap_and_missing_zero_share(self):
        for switches in [('--contexts', '1048576'),
                         ('--contexts', '8192'),
                         ('--cpu-shares', '.5', '1')]:
            with self.subTest(switches=switches):
                args = parser().parse_args(['--output', '/tmp/unused-profile.jsonl', *switches])
                with self.assertRaises(ValueError):
                    validate_args(args)

    def test_interpolate_rejects_extrapolation_and_duplicate_fit_points(self):
        self.assertEqual(interpolate([(10, 2.), (30, 6.)], 20), 4.)
        for points, tokens in [([(10, 2.), (30, 6.)], 31),
                               ([(10, 2.), (10, 3.)], 10),
                               ([(10, float('nan')), (30, 6.)], 20)]:
            with self.assertRaises(ValueError):
                interpolate(points, tokens)

    def profile_fixture(self):
        rows = [{'event': 'started', 'environment': {'device': 'cuda', 'host': 'test'}}]
        for share, times in [(0., [2., 3., 4.]), (.5, [3., 99., 5.]), (1., [6., 8., 10.])]:
            for n, split, timing in zip([100, 200, 300], ['fit', 'holdout', 'fit'], times):
                rows.append(dict(event='measurement', operation='split_concurrent', threads=4,
                                 block_size=16, retrieval_fraction=1., cpu_share=share, heads=32,
                                 rank=512, shared_dim=64, key_tile=4096, storage_dtype='bfloat16',
                                 nope_dim=128, value_dim=128,
                                 host_cache_pinned=True,
                                 compute_dtype='float32', layout='compressed', selected_tokens=n,
                                 context_tokens=n, dataset=split, median_ms=timing,
                                 samples_ms=[timing, timing, timing]))
        return rows + [{'event': 'experiment_complete'}]

    def test_holdout_is_not_fit_and_zero_share_can_win(self):
        result = summarize(self.profile_fixture())
        self.assertEqual(result['status'], 'heldout_validation_failed')
        row = next(r for r in result['validations'] if r['cpu_share'] == .5)
        self.assertEqual(row['predicted_ms'], 4.)  # 99-ms holdout not leaked into fit.
        self.assertEqual(row['measured_ms'], 99.)
        self.assertEqual(result['recommendations'], [])
        self.assertFalse(result['validation_gate']['pass_'])
        self.assertEqual(result['exploratory_candidates'][0]['predicted_cpu_share'], 0.)
        self.assertEqual(result['exploratory_candidates'][0]['measured_best_cpu_share'], 0.)

    def test_accurate_holdout_model_passes_explicit_error_gate(self):
        rows = self.profile_fixture()
        for row in rows:
            if row.get('median_ms') == 99.:
                row.update(median_ms=4., samples_ms=[4., 4., 4.])
        result = summarize(rows)
        self.assertEqual(result['status'], 'validated_for_benchmark')
        self.assertTrue(result['validation_gate']['pass_'])
        self.assertEqual(result['recommendations'][0]['predicted_cpu_share'], 0.)

    def test_adapter_cost_never_uses_packed_path_measurements(self):
        rows = self.profile_fixture()
        added = []
        for row in rows:
            if row.get('event') == 'measurement':
                adapter = dict(row, operation='dispatch_serial', median_ms=row['median_ms'] * 10)
                adapter['samples_ms'] = [x * 10 for x in row['samples_ms']]
                added.append(adapter)
        result = summarize(rows[:-1] + added + rows[-1:])
        packed = next(r for r in result['validations']
                      if r['operation'] == 'split_concurrent' and r['cpu_share'] == 0.)
        adapter = next(r for r in result['validations']
                       if r['operation'] == 'dispatch_serial' and r['cpu_share'] == 0.)
        self.assertEqual(adapter['predicted_ms'], packed['predicted_ms'] * 10)

    def test_cpu_only_and_incomplete_runs_cannot_calibrate(self):
        rows = self.profile_fixture()
        rows[0]['environment']['device'] = 'cpu'
        self.assertEqual(summarize(rows)['status'], 'cpu_only_no_split_calibration')
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_raw_samples_are_source_of_truth(self):
        rows = self.profile_fixture()
        rows[1]['median_ms'] = 999.
        with self.assertRaises(ValueError):
            summarize(rows)


if __name__ == '__main__':
    unittest.main()
