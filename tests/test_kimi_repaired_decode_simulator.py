import unittest

from analysis.kimi_repaired_decode_simulator import latency_at, observed_outcomes, rank_paths


class RepairedDecodeSimulatorTests(unittest.TestCase):
    def test_uses_only_bracketing_anchors_for_each_configuration(self):
        gpu = dict(name='gpu', backend='absorbed', fraction=1., share=0.)
        cpu = dict(name='cpu', backend='split', fraction=1., share=.25)
        model = [
            dict(config=gpu, anchors=[
                dict(n=32, median_ms=20, payload_bytes=200),
                dict(n=128, median_ms=80, payload_bytes=800),
                dict(n=512, median_ms=200, payload_bytes=3200)]),
            dict(config=cpu, anchors=[
                dict(n=32, median_ms=10, payload_bytes=150),
                dict(n=128, median_ms=90, payload_bytes=600)]),
        ]
        self.assertEqual(latency_at(model[0]['anchors'], 80), (50, 500, 32, 128))
        self.assertIsNone(latency_at(model[0]['anchors'], 1024))
        self.assertEqual([r['config']['name'] for r in rank_paths(model, 64, 1.)], ['cpu', 'gpu'])
        self.assertEqual([r['config']['name'] for r in rank_paths(model, 256, 1.)], ['gpu'])
        self.assertEqual(rank_paths(model, 64, .1), [])

    def test_uses_fastest_gpu_baseline_and_requires_every_repeat_for_win(self):
        fastest = dict(n=32, config=dict(fraction=.1, share=0., name='gpu-fast'),
                       median_ms=100, repeat_ms=[100]*6, payload_bytes=200)
        other_gpu = dict(n=32, config=dict(fraction=.1, share=0., name='gpu-slow'),
                         median_ms=120, repeat_ms=[120]*6, payload_bytes=200)
        cpu = dict(n=32, config=dict(fraction=.1, share=.25, name='cpu'),
                   median_ms=90, repeat_ms=[90, 90, 90, 90, 90, 105], payload_bytes=150)
        result = observed_outcomes([other_gpu, fastest, cpu])[0]
        self.assertEqual(result['gpu_best'], 'gpu-fast')
        self.assertAlmostEqual(result['cpu_gain_pct'], 10)
        self.assertEqual(result['kv_reduction_pct'], 25)
        self.assertEqual(result['wins'], 5)
        self.assertFalse(result['confirmed_gain'])
        cpu['repeat_ms'][-1] = 90
        self.assertTrue(observed_outcomes([fastest, cpu])[0]['confirmed_gain'])


if __name__ == '__main__':
    unittest.main()
