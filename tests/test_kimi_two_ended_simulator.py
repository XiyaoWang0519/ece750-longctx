import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from analysis.kimi_two_ended_simulator import (
    MLA_LAYERS, STEPS, break_even_context, calibrate, fit_share_curve, held_out_errors,
    interpolate, simulate_decode, simulate_layer,
)


def model(rest=500., gpu_us_per_token=.03, cpu_rate=5000., overhead=.5):
    lengths = (32768, 131072, 524288, 1048576)
    return dict(rest_ms=rest,
                gpu_only_ms=[(n, rest + STEPS*MLA_LAYERS*n*gpu_us_per_token/1e3) for n in lengths],
                cpu_tokens_per_ms=[(n, cpu_rate) for n in lengths], overhead_ms=overhead)


class ShareCurveTests(unittest.TestCase):
    def test_recovers_balance_law_and_predicts_held_out_shares(self):
        shares = [.05, .1, .15, .2, .25, .35, .5, .75]
        times = [1000 + max(400*(1-s), 1600*s) for s in shares]
        a, bg, bc = fit_share_curve(shares, times)
        self.assertAlmostEqual(a, 1000, places=6)
        self.assertAlmostEqual(bg, 400, places=6)
        self.assertAlmostEqual(bc, 1600, places=6)
        self.assertLess(max(held_out_errors(shares, times)), 1e-6)

    def test_interpolation_refuses_to_extrapolate(self):
        self.assertEqual(interpolate([(10, 1), (20, 3)], 15), 2)
        with self.assertRaises(ValueError):
            interpolate([(10, 1), (20, 3)], 21)


class LayerTests(unittest.TestCase):
    def test_hand_checked_pipeline(self):
        # GPU claims 8 and 4 at t=0. After 1 ms it claims the last 4 tokens not
        # taken by the CPU's 1-token tiles at 1 token/ms.
        layer = simulate_layer(20, 8, 1, 1., 8.)
        self.assertEqual(layer['cpu_tokens'] + layer['gpu_tokens'], 20)
        self.assertEqual(layer['gpu_tokens'], 19)
        self.assertEqual(layer['cpu_tokens'], 1)
        self.assertAlmostEqual(layer['cpu_ms'], 1.)
        self.assertAlmostEqual(layer['gpu_ms'], 19/8)

    def test_small_tiles_reach_the_equal_time_split(self):
        layer = simulate_layer(1_000_000, 256, 256, 5000., 35000.)
        self.assertAlmostEqual(layer['cpu_tokens']/1_000_000, 1/8, delta=.001)
        self.assertAlmostEqual(layer['cpu_ms'], layer['gpu_ms'], delta=.1)

    def test_paced_claims_remove_the_cpu_idle_tail(self):
        args = 524288, 32768, 1024, 5540., 53800.
        fixed = simulate_layer(*args)
        paced = simulate_layer(*args, paced=True)
        self.assertGreater(fixed['gpu_ms'] - fixed['cpu_ms'], .5)
        self.assertLess(abs(paced['gpu_ms'] - paced['cpu_ms']), .2)
        self.assertLess(max(paced['cpu_ms'], paced['gpu_ms']), max(fixed['cpu_ms'], fixed['gpu_ms']))
        self.assertEqual(paced['cpu_tokens'] + paced['gpu_tokens'], args[0])

    def test_invalid_layers(self):
        for args in ((0, 8, 1, 1., 1.), (8, 0, 1, 1., 1.), (8, 8, 1, 0., 1.)):
            with self.assertRaises(ValueError):
                simulate_layer(*args)


class DecodeTests(unittest.TestCase):
    def test_gain_needs_saved_time_to_exceed_overhead(self):
        m = model()
        fast = simulate_decode(m, 1048576, overhead_ms=0)
        self.assertLess(fast['change_pct'], 0)
        slow = simulate_decode(m, 1048576, overhead_ms=100)
        self.assertGreater(slow['change_pct'], 0)
        self.assertAlmostEqual(fast['gpu_only_ms'], m['gpu_only_ms'][-1][1])

    def test_slow_cpu_costs_at_most_its_tile_and_overhead(self):
        m = model()
        result = simulate_decode(m, 524288, cpu_speed=1e-3, overhead_ms=0, cpu_tile=1)
        self.assertLess(result['balance_share_pct'], .05)
        self.assertLess(abs(result['change_pct']), 3)

    def test_break_even_is_where_savings_cover_overhead(self):
        m = model()
        answer = break_even_context(m)
        self.assertIsNotNone(answer)
        self.assertLess(simulate_decode(m, answer)['change_pct'], 0)
        self.assertIsNone(break_even_context(m, overhead_ms=1000))

    def test_rejects_unsupported_context(self):
        with self.assertRaises(ValueError):
            simulate_decode(model(), 4096)


class CalibrationTests(unittest.TestCase):
    def test_calibrates_from_archived_table_shapes(self):
        fields = ['config_name', 'backend', 'fraction', 'execution', 'prefetch', 'threads',
                  'key_tile', 'context_tokens', 'cpu_share', 'measured_training_total_ms']
        rows = []
        for n in (32768, 524288):
            gpu = 500 + STEPS*MLA_LAYERS*n*.03/1e3
            rows.append(dict(config_name='absorbed-full', backend='absorbed', fraction='1.0',
                             execution='serial', prefetch='False', threads='6', key_tile='32768',
                             context_tokens=n, cpu_share='0.0', measured_training_total_ms=gpu))
            bc = STEPS*MLA_LAYERS*n/5000
            for share in (.05, .1, .2, .25, .5, .75):
                rows.append(dict(config_name=f'split-{share}', backend='split', fraction='1.0',
                                 execution='concurrent', prefetch='False', threads='6', key_tile='4096',
                                 context_tokens=n, cpu_share=share,
                                 measured_training_total_ms=700 + max(.2*bc*(1-share), bc*share)))
        trace = dict(event='resident_trace', workload='train128k', fraction=1., execution='concurrent',
                     host_spans=[dict(name='query_d2h', start_ns=0, end_ns=100_000),
                                 dict(name='partial_h2d_merge', start_ns=0, end_ns=400_000)])
        with tempfile.TemporaryDirectory() as folder:
            table, log = Path(folder, 'paths.csv'), Path(folder, 'trace.jsonl')
            with table.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            log.write_text(json.dumps(trace) + '\n')
            result = calibrate(table, log)
        self.assertAlmostEqual(result['rest_ms'], 500, places=4)
        self.assertAlmostEqual(result['overhead_ms'], .5)
        for _, rate in result['cpu_tokens_per_ms']:
            self.assertAlmostEqual(rate, 5000, places=3)
        self.assertLess(result['share_curve_backtest']['max_pct'], 1e-6)

    def test_simulator_does_not_import_torch(self):
        code = ("import sys; import analysis.kimi_two_ended_simulator; "
                "raise SystemExit('torch' in sys.modules)")
        subprocess.run([sys.executable, '-c', code], check=True, cwd=Path(__file__).resolve().parents[1])


if __name__ == '__main__':
    unittest.main()
