import copy
import unittest
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache

from bench.kimi_capacity_probe import tiny_model
from kvoffload.kimi_capacity import CpuLatents, KimiCapacityOffload, install_reference_kda
from kvoffload.kimi_latent import absorbed_decode
from kvoffload.kimi_microbound import MicroBoundSelector
from kvoffload.kimi_split import split_decode


class SplitTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(191)
        install_reference_kda()
        self.model = tiny_model()
        self.module = self.model.model.layers[3].self_attn

    def fixture(self):
        module = self.module
        store = CpuLatents(29, module.kv_lora_rank, module.qk_rope_head_dim, torch.float32)
        store.append(torch.randn(1, 1, 29, module.kv_lora_rank),
                     torch.randn(1, 1, 29, module.qk_rope_head_dim))
        query = torch.randn(1, module.num_heads, 1, module.qk_head_dim)
        return module, store, query

    @torch.inference_mode()
    def test_all_shares_match_absorbed_without_expanding_history(self):
        module, store, query = self.fixture()
        expected = absorbed_decode(module, query, store, key_tile=7)
        weights = module.kv_b_proj.weight.detach().clone()
        for share in (0., .13, .5, 1.):
            stats = []
            with patch.object(module, 'expand_kv', side_effect=AssertionError('history expansion')):
                actual = split_decode(module, query, store, 5, share, stats=stats)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
            self.assertEqual(stats[0]['cpu_tokens'], int(29 * share))
            self.assertEqual(stats[0]['cpu_tokens'] + stats[0]['gpu_tokens'], 29)
            self.assertEqual(stats[0]['kv_h2d_bytes'], 0)  # CPU-only test.
        torch.testing.assert_close(module.kv_b_proj.weight, weights, atol=0, rtol=0)

    @torch.inference_mode()
    def test_microbound_selected_union_matches_existing_selected_backend(self):
        module, store, query = self.fixture()
        selector = MicroBoundSelector(29, block_size=4, micro_size=2,
                                      fraction=.1, sink_blocks=1, recent_blocks=1)
        selector.observe(module, store, store.latent[None, None], store.shared[None, None], 0)
        expected = selector.decode(module, query, store, key_tile=3)
        for share in (0., .4, 1.):
            actual = split_decode(module, query, store, 3, share, selector=selector)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)

    @torch.inference_mode()
    def test_discontinuous_target_and_invalid_targets(self):
        module, store, query = self.fixture()
        positions = torch.tensor([0, 1, 6, 8, 9, 28])
        packed = CpuLatents(6, module.kv_lora_rank, module.qk_rope_head_dim, torch.float32)
        packed.append(store.latent[positions][None, None], store.shared[positions][None, None])
        expected = absorbed_decode(module, query, packed, key_tile=4)
        actual = split_decode(module, query, store, 2, .5, selected_positions=positions)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
        for bad in (torch.tensor([], dtype=torch.long), torch.tensor([0, 0]),
                    torch.tensor([0, 29]), torch.tensor([-1, 0])):
            with self.assertRaises(ValueError):
                split_decode(module, query, store, selected_positions=bad)
        for share in (-1., 1.1, float('nan')):
            with self.assertRaises(ValueError):
                split_decode(module, query, store, cpu_share=share)

    @torch.inference_mode()
    def test_whole_model_short_decode_matches_absorbed_and_default_unchanged(self):
        ids = torch.randint(3, self.model.config.vocab_size, (1, 31))
        adapter = KimiCapacityOffload(self.model, 31, query_tile=5, key_tile=7,
                                     decode_key_tile=3)
        self.assertEqual(adapter.decode_backend, 'expanded')
        self.assertEqual(adapter.prefill_backend, 'reference')
        try:
            cache = DynamicCache(config=self.model.config)
            self.model(ids[:, :28], past_key_values=cache, use_cache=True,
                       position_ids=torch.arange(28)[None],
                       attention_mask={'full_attention': None, 'linear_attention': None})
            saved = copy.deepcopy(cache)
            outputs = []
            for backend, share in [('absorbed', 0.), ('split', 0.), ('split', .25), ('split', 1.)]:
                adapter.decode_backend, adapter.split_cpu_share = backend, share
                cache = copy.deepcopy(saved)
                for store in adapter.stores.values():
                    store.length = 28
                logits = []
                for position in range(28, 31):
                    logits.append(self.model(ids[:, position:position+1],
                        past_key_values=cache, use_cache=True,
                        position_ids=torch.tensor([[position]]),
                        attention_mask={'full_attention': None, 'linear_attention': None}).logits)
                outputs.append(torch.cat(logits, dim=1))
            for actual in outputs[1:]:
                torch.testing.assert_close(actual, outputs[0], atol=2e-5, rtol=2e-4)
            self.assertEqual(len(adapter.split_stats), 9)
        finally:
            adapter.close()


if __name__ == '__main__':
    unittest.main()
