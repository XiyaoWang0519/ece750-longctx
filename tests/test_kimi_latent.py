import unittest
import copy
from unittest.mock import patch
import torch
from transformers.cache_utils import DynamicCache
from bench.kimi_capacity_probe import tiny_model
from kvoffload.kimi_capacity import CpuLatents, KimiCapacityOffload, exact_mla_attention, install_reference_kda
from kvoffload.kimi_latent import absorbed_decode


class LatentTests(unittest.TestCase):
    def setUp(self):
        install_reference_kda()
        torch.manual_seed(173)
        torch.set_num_threads(2)
        self.module = tiny_model().model.layers[3].self_attn

    def fixture(self, dtype):
        m = self.module.to(dtype)
        c = CpuLatents(23, m.kv_lora_rank, m.qk_rope_head_dim, dtype)
        c.append(torch.randn(1, 1, 23, m.kv_lora_rank).to(dtype),
                 torch.randn(1, 1, 23, m.qk_rope_head_dim).to(dtype))
        q = torch.randn(1, m.num_heads, 1, m.qk_head_dim).to(dtype)
        return m, c, q

    @torch.inference_mode()
    def test_fp32_matches_expanded_without_calling_expansion(self):
        m, c, q = self.fixture(torch.float32)
        expected = exact_mla_attention(m, q, c, 22, key_tile=5)
        with patch.object(m, 'expand_kv', side_effect=AssertionError('history expansion')):
            actual = absorbed_decode(m, q, c, key_tile=7)
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-5)

    @torch.inference_mode()
    def test_bf16_reordering_error_is_measured(self):
        m, c, q = self.fixture(torch.bfloat16)
        expected = exact_mla_attention(m, q, c, 22, key_tile=5).float()
        actual = absorbed_decode(m, q, c, key_tile=7).float()
        self.assertLess(((actual-expected).norm()/expected.norm()).item(), .015)
        self.assertEqual(c.latent.dtype, torch.bfloat16)

    @torch.inference_mode()
    def test_oracle_matches_explicit_per_head_topk(self):
        m, c, q = self.fixture(torch.float32)
        k, v = m.expand_kv(c.latent[None, None], c.shared[None, None])
        scores = (q @ k.transpose(-1, -2)) * m.scaling
        selected = scores.topk(3, dim=-1).indices
        mask = torch.full_like(scores, -torch.inf).scatter_(-1, selected, 0)
        expected = ((scores+mask).softmax(-1) @ v).transpose(1, 2).reshape(1, 1, -1)
        stats = []
        actual = absorbed_decode(m, q, c, key_tile=2, fraction=.1, stats=stats)
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-5)
        self.assertEqual(stats[0]['per_head_selected_tokens'], 3)
        self.assertLessEqual(stats[0]['selected_union_tokens'], 6)
        self.assertTrue(torch.isfinite(actual).all())

    @torch.inference_mode()
    def test_whole_model_decode_and_snapshot_reset(self):
        model = tiny_model().float().eval()
        ids = torch.randint(3, model.config.vocab_size, (1, 25))
        dense = model(ids, use_cache=False).logits[:, -1:]
        adapter = KimiCapacityOffload(model, 25, query_tile=7, key_tile=5,
                                     decode_backend='absorbed', decode_key_tile=3)
        try:
            cache = DynamicCache(config=model.config)
            model(ids[:, :24], past_key_values=cache, use_cache=True,
                  position_ids=torch.arange(24)[None],
                  attention_mask={'full_attention': None, 'linear_attention': None})
            saved = copy.deepcopy(cache)
            outputs = []
            for fraction in (1., .1, 1.):
                cache = copy.deepcopy(saved)
                for store in adapter.stores.values():
                    store.length = 24
                adapter.history_fraction = fraction
                outputs.append(model(ids[:, 24:], past_key_values=cache, use_cache=True,
                                     position_ids=torch.tensor([[24]]),
                                     attention_mask={'full_attention': None, 'linear_attention': None}).logits)
            torch.testing.assert_close(outputs[0], dense, atol=2e-5, rtol=2e-4)
            torch.testing.assert_close(outputs[0], outputs[2], atol=0, rtol=0)
        finally:
            adapter.close()


if __name__ == '__main__':
    unittest.main()
