from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch

from bench.kimi_full_range_compare import EXACT_PAIRS, NUMERIC_PAIRS, keep_original_math, load_legacy
import tests.test_kimi_split as split_tests

ARCHIVE = Path(__file__).parents[1] / 'results/kimi-full-history-range-20261118/benchmark-source.tgz'


class RangeControlTests(unittest.TestCase):
    setUp = split_tests.SplitTests.setUp
    fixture = split_tests.SplitTests.fixture

    @torch.inference_mode()
    def test_range_control_is_bit_equal_to_the_archived_split(self):
        with tempfile.TemporaryDirectory() as directory, tarfile.open(ARCHIVE) as archive:
            path = Path(directory) / 'legacy_split.py'
            path.write_bytes(archive.extractfile('./legacy_split.py').read())
            legacy = load_legacy(path)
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
