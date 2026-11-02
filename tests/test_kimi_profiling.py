import unittest

import torch

from kvoffload.kimi_capacity import CpuLatents
from kvoffload.kimi_profiling import interval_union_us, repeat_cpu_cache_for_replay


class ProfilingTests(unittest.TestCase):
    def test_overlapping_device_activities_are_not_double_counted(self):
        self.assertEqual(interval_union_us([(10, 20), (5, 12), (6, 8), (22, 25)]), 18)
        self.assertEqual(interval_union_us([]), 0)

    def test_replay_fills_physical_non_power_of_two_history(self):
        store = CpuLatents(11, 2, 1, torch.bfloat16)
        seed = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.bfloat16)
        store.latent[:3].copy_(seed)
        store.shared[:3].copy_(seed[:, :1])
        store.length = 3
        adapter = type('Adapter', (), {'stores': {0: store}})()
        repeat_cpu_cache_for_replay(adapter, 11)
        torch.testing.assert_close(store.latent, seed.repeat(4, 1)[:11])
        torch.testing.assert_close(store.shared, seed[:, :1].repeat(4, 1)[:11])
        self.assertEqual(store.length, 11)
        with self.assertRaises(ValueError):
            repeat_cpu_cache_for_replay(adapter, 12)


if __name__ == '__main__':
    unittest.main()
