from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache

from bench.kimi_full_range_compare import EXACT_PAIRS, NUMERIC_PAIRS, keep_original_math, load_legacy
from kvoffload.kimi_capacity import KimiCapacityOffload
import tests.test_kimi_split as split_tests

ARCHIVE = Path(__file__).parents[1] / 'results/kimi-full-history-range-20261118/benchmark-source.tgz'


class RangeControlTests(unittest.TestCase):
    setUp = split_tests.SplitTests.setUp
    fixture = split_tests.SplitTests.fixture

    def legacy(self):
        with tempfile.TemporaryDirectory() as directory, tarfile.open(ARCHIVE) as archive:
            path = Path(directory) / 'legacy_split.py'
            path.write_bytes(archive.extractfile('./legacy_split.py').read())
            return load_legacy(path)

    @torch.inference_mode()
    def test_archived_split_runs_through_the_current_adapter(self):
        legacy = self.legacy()
        ids = torch.randint(3, self.model.config.vocab_size, (1, 30))
        mask = {'full_attention': None, 'linear_attention': None}
        for execution, share in (('serial', 0.), ('serial', .25), ('concurrent', .25)):
            adapter = KimiCapacityOffload(self.model, 30, query_tile=5, key_tile=7,
                                          decode_backend='split', decode_key_tile=3,
                                          split_cpu_share=share, split_execution=execution)
            try:
                with self.subTest(execution=execution, share=share), \
                     patch('kvoffload.kimi_split.split_decode', legacy):
                    cache = DynamicCache(config=self.model.config)
                    self.model(ids[:, :29], past_key_values=cache, use_cache=True,
                               position_ids=torch.arange(29)[None], attention_mask=mask)
                    self.model(ids[:, 29:30], past_key_values=cache, use_cache=True,
                               position_ids=torch.tensor([[29]]), attention_mask=mask)
                    self.assertEqual({row['cpu_tokens'] for row in adapter.split_stats},
                                     {int(30 * share)})
            finally:
                adapter.close()

    def test_archived_split_rejects_a_separate_cpu_tile(self):
        with self.assertRaisesRegex(ValueError, 'separate CPU key tile'):
            self.legacy()(None, None, None, cpu_key_tile=1024)

    @torch.inference_mode()
    def test_range_control_is_bit_equal_to_the_archived_split(self):
        legacy = self.legacy()
        module, store, query = self.fixture()
        for tile in (1, 5, 29, 64):
            with self.subTest(tile=tile), \
                 patch('kvoffload.kimi_split._OnlineSoftmax', side_effect=AssertionError('online softmax')):
                expected = legacy(module, query, store, tile, 0.)
                torch.testing.assert_close(keep_original_math(module, query, store, tile),
                                           expected, atol=0, rtol=0)

    def test_changed_mixed_arithmetic_is_compared_numerically(self):
        pair = ('old-25pct', 'new-25pct-4096')
        self.assertNotIn(pair, EXACT_PAIRS)
        self.assertIn(pair, NUMERIC_PAIRS)
        self.assertTrue(set(EXACT_PAIRS) < set(NUMERIC_PAIRS))


if __name__ == '__main__':
    unittest.main()
