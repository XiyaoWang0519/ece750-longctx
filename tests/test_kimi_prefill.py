import unittest
from unittest.mock import patch

import torch
from test_kimi_capacity import CapacityTests
from kvoffload.kimi_capacity import CpuLatents, exact_mla_attention, KimiCapacityOffload
from kvoffload.kimi_prefill import flash_mla_prefill, merge_partials, _flash_tile, _masked_tile


def dense_tile(q, k, v, scale):
    scores = q.float() @ k.float().transpose(-1, -2) * scale
    return scores.softmax(-1) @ v.float(), scores.logsumexp(-1)


class PrefillTests(unittest.TestCase):
    def setUp(self):
        fixture = CapacityTests()
        fixture.setUp()
        self.model = fixture.model
        self.module = self.model.model.layers[3].self_attn

    @torch.inference_mode()
    def test_tiled_merge_matches_full_attention_across_boundaries(self):
        m = self.module
        store = CpuLatents(43, m.kv_lora_rank, m.qk_rope_head_dim, torch.float32)
        store.append(torch.randn(1, 1, 43, m.kv_lora_rank), torch.randn(1, 1, 43, m.qk_rope_head_dim))
        for start, length in ((0, 19), (7, 17), (32, 11)):
            q = torch.randn(1, m.num_heads, length, m.qk_head_dim)
            reference = exact_mla_attention(m, q, store, start, query_tile=5, key_tile=7)
            stats = {}
            with patch('kvoffload.kimi_prefill._flash_tile', side_effect=dense_tile):
                actual = flash_mla_prefill(m, q, store, start, query_tile=5, key_tile=7, stats=stats)
            torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
            self.assertGreater(stats['masked_tiles'], 0)
            self.assertGreater(stats['flash_tiles'], 0)

    def test_merge_handles_empty_rows_and_unequal_normalizers(self):
        output, lse = merge_partials(torch.zeros(1, 2, 3), torch.full((1, 2), -torch.inf),
                                    torch.zeros(1, 2, 3), torch.full((1, 2), -torch.inf))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isneginf(lse).all())
        output, lse = merge_partials(torch.ones(1, 1, 1), torch.tensor([[0.]]),
                                    torch.tensor([[[7.]]]), torch.tensor([[torch.log(torch.tensor(3.))]]))
        torch.testing.assert_close(output, torch.tensor([[[5.5]]]))
        torch.testing.assert_close(lse, torch.tensor([[torch.log(torch.tensor(4.))]]))

    def test_boundary_does_not_read_future_values(self):
        q, k, v = torch.randn(1, 2, 4, 8), torch.randn(1, 2, 9, 8), torch.randn(1, 2, 9, 6)
        a, _ = _masked_tile(q, k, v, .3, query_start=3, key_start=0)
        v[..., 4:, :] = 10000
        b, _ = _masked_tile(q, k, v, .3, query_start=3, key_start=0)
        torch.testing.assert_close(a[..., 0, :], b[..., 0, :], atol=0, rtol=0)

    def test_flash_cannot_silently_run_math_on_cpu(self):
        with self.assertRaises(ValueError):
            _flash_tile(torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 4, 8), torch.zeros(1, 2, 4, 6), .2)

    def test_reference_remains_default_and_invalid_backend_rejected(self):
        adapter = KimiCapacityOffload(self.model, 43)
        self.assertEqual(adapter.prefill_backend, 'reference')
        adapter.close()
        with self.assertRaises(ValueError):
            KimiCapacityOffload(self.model, 43, prefill_backend='unknown')

    @torch.inference_mode()
    def test_model_prefill_integration_and_decode_dispatch(self):
        from transformers.cache_utils import DynamicCache
        ids = torch.randint(3, 71, (1, 19))
        outputs = []
        for backend in ('reference', 'flash_tiled'):
            adapter = KimiCapacityOffload(self.model, 19, query_tile=3, key_tile=4, prefill_backend=backend)
            cache = DynamicCache(config=self.model.config)
            pieces, start = [], 0
            try:
                with patch('kvoffload.kimi_prefill._flash_tile', side_effect=dense_tile):
                    for count in (5, 7, 4, 1, 1, 1):
                        previous_stats = dict(adapter.prefill_stats)
                        pieces.append(self.model(ids[:, start:start+count], past_key_values=cache,
                            position_ids=torch.arange(start, start+count)[None], use_cache=True,
                            attention_mask={'full_attention': None, 'linear_attention': None}).logits)
                        if count == 1:
                            self.assertEqual(adapter.prefill_stats, previous_stats)
                        start += count
                outputs.append(torch.cat(pieces, dim=1))
                if backend == 'flash_tiled':
                    self.assertGreater(adapter.prefill_stats['flash_tiles'], 0)
            finally:
                adapter.close()
        torch.testing.assert_close(outputs[0], outputs[1], atol=2e-5, rtol=2e-4)


if __name__ == '__main__':
    unittest.main()
