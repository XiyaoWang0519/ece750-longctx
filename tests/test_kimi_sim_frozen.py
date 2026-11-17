import tempfile
import unittest
from pathlib import Path
import torch
from bench.kimi_sim_frozen import tree_copy, tree_hashes, geometry


class FrozenReplayTests(unittest.TestCase):
    def test_cache_tree_safe_roundtrip_and_independence(self):
        state = {'conv': {0: torch.randn(2, 5, dtype=torch.bfloat16)},
                 'recurrent': [torch.randn(3, 4), None], 'device': torch.device('cpu'),
                 'dtype': torch.float32, 'initialized': True}
        snapshot = tree_copy(state, 'cpu'); hashes = tree_hashes(snapshot)
        state['conv'][0].zero_()
        self.assertNotEqual(tree_hashes(state), hashes)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'cache.pt'; torch.save(snapshot, path)
            self.assertEqual(tree_hashes(torch.load(path, weights_only=True)), hashes)
        snapshot['recurrent'][0][0, 0] += 1
        self.assertNotEqual(tree_hashes(snapshot), hashes)

    def test_geometry_splits_runs_and_tiles_at_partition_boundary(self):
        positions = torch.cat([torch.arange(5), torch.arange(10, 15)])
        self.assertEqual(geometry(positions, .3, tile=4),
                         dict(selected=10, mixed=1, cpu_tokens=3, cpu_runs=1, cpu_tiles=1,
                              gpu_tokens=7, gpu_runs=2, gpu_tiles=3))
        self.assertEqual(geometry(positions, 0)['cpu_tiles'], 0)
        self.assertEqual(geometry(positions, 1)['gpu_tokens'], 0)

if __name__ == '__main__': unittest.main()
