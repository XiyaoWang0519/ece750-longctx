import copy
import os
import unittest
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache

from bench.kimi_capacity_probe import tiny_model
from kvoffload.kimi_capacity import CpuLatents, KimiCapacityOffload, install_reference_kda
from kvoffload.kimi_cpu_attention import partition_positions, select_token_positions
from kvoffload.kimi_latent import absorbed_decode, iter_gpu_batches
from kvoffload.kimi_microbound import MicroBoundSelector
from kvoffload.kimi_split import (
    DEFAULT_CPU_KEY_TILE, _batch_spans, _block_runs, _partition_partial,
    _runs, _split_runs, split_decode,
)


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
    def test_full_history_skips_partition_checks_and_keeps_trace_and_counts(self):
        module, store, query = self.fixture()
        selector = MicroBoundSelector(29, block_size=4, micro_size=2, fraction=1.)
        traces = []
        selector.trace_callback = lambda layer, blocks, length: traces.append(
            (layer.layer_idx, blocks, length))
        expected_mixed = split_decode(module, query, store, 5, .25,
                                      selected_positions=torch.arange(29))
        expected_gpu = absorbed_decode(module, query, store, key_tile=5)
        stats = []
        with patch.object(selector, 'select_blocks', side_effect=AssertionError('block scoring')), \
             patch('kvoffload.kimi_split.partition_positions', side_effect=AssertionError('partition')):
            actual_gpu = split_decode(module, query, store, 5, 0., selector=selector, stats=stats)
            actual_mixed = split_decode(module, query, store, 5, .25, selector=selector, stats=stats)
        torch.testing.assert_close(actual_gpu, expected_gpu, atol=0, rtol=0)
        torch.testing.assert_close(actual_mixed, expected_mixed, atol=0, rtol=0)
        self.assertEqual(traces, [(module.layer_idx, list(range(8)), 29)] * 2)
        self.assertEqual([(s['cpu_tokens'], s['gpu_tokens']) for s in stats], [(0, 29), (7, 22)])
        self.assertEqual(selector.metrics['layer_decodes'], 2)
        self.assertEqual(selector.metrics['selected_tokens'], 58)
        self.assertEqual(selector.metrics['index_d2h_bytes'], 0)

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

    @torch.inference_mode()
    def test_sparse_selector_skips_token_expansion_and_matches_position_reference(self):
        module, store, query = self.fixture()
        selector = MicroBoundSelector(29, block_size=4, micro_size=2,
                                      fraction=.1, sink_blocks=1, recent_blocks=1)
        selector.observe(module, store, store.latent[None, None], store.shared[None, None], 0)
        expected = selector.decode(module, query, store, key_tile=3)
        with patch('kvoffload.kimi_cpu_attention.absorbed_partial', side_effect=AssertionError('legacy partial')), \
             patch('kvoffload.kimi_cpu_attention.select_token_positions', side_effect=AssertionError('token expansion')), \
             patch('kvoffload.kimi_split.partition_positions', side_effect=AssertionError('tensor partition')):
            for share in (0., .25, .5, 1.):
                actual = split_decode(module, query, store, 3, share, selector=selector)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)

        for blocks in ([5, 0, 5, 7, 1], [0], [7, 6]):
            runs = _block_runs(29, blocks, 4)
            ref_pos = select_token_positions(29, blocks, 4)
            for share in (0., .125, .25, .5, .75, 1.):
                ref_cpu, ref_gpu = partition_positions(ref_pos, share)
                cpu_tokens = int(sum(e - b for b, e in runs) * share)
                cpu_runs, gpu_runs = _split_runs(runs, cpu_tokens)
                self.assertEqual(cpu_runs, list(_runs(ref_cpu)))
                self.assertEqual(gpu_runs, list(_runs(ref_gpu)))

    @torch.inference_mode()
    def test_decoupled_cpu_and_gpu_key_tiles(self):
        module, store, query = self.fixture()
        expected = absorbed_decode(module, query, store, key_tile=7)
        stats = []
        actual = split_decode(module, query, store, key_tile=32768, cpu_share=.5, stats=stats)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
        self.assertEqual(stats[0]['gpu_key_tile'], 32768)
        self.assertEqual(stats[0]['cpu_key_tile'], DEFAULT_CPU_KEY_TILE)

        seen_tiles = []
        orig = _partition_partial

        def spy(*args):
            seen_tiles.append(args[-1])
            return orig(*args)

        stats.clear()
        with patch('kvoffload.kimi_split._partition_partial', side_effect=spy):
            actual = split_decode(module, query, store, key_tile=11, cpu_share=.5,
                                  cpu_key_tile=3, stats=stats)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
        self.assertEqual(seen_tiles, [11, 3])
        self.assertEqual(stats[0]['gpu_key_tile'], 11)
        self.assertEqual(stats[0]['cpu_key_tile'], 3)
        for bad in (0, -4, True):
            with self.assertRaises(ValueError):
                split_decode(module, query, store, cpu_key_tile=bad)

        adapter = KimiCapacityOffload(self.model, 31, query_tile=5, key_tile=7,
                                      decode_backend='split', decode_key_tile=11,
                                      split_cpu_share=.5, split_cpu_key_tile=3)
        try:
            cache = DynamicCache(config=self.model.config)
            ids = torch.randint(3, self.model.config.vocab_size, (1, 10))
            self.model(ids[:, :8], past_key_values=cache, use_cache=True,
                       position_ids=torch.arange(8)[None],
                       attention_mask={'full_attention': None, 'linear_attention': None})
            self.model(ids[:, 8:9], past_key_values=cache, use_cache=True,
                       position_ids=torch.tensor([[8]]),
                       attention_mask={'full_attention': None, 'linear_attention': None})
            self.assertTrue(all(s['gpu_key_tile'] == 11 and s['cpu_key_tile'] == 3
                                for s in adapter.split_stats))
        finally:
            adapter.close()

    def test_batch_spans_and_tile_streamer_preserve_exact_order(self):
        # Single contiguous run stays one slice per tile.
        self.assertEqual(_batch_spans([(0, 10)], 4), [[(0, 4)], [(4, 8)], [(8, 10)]])
        # Fragmented runs coalesce into tile-bounded batches without exceeding tile size.
        batches = _batch_spans([(0, 2), (5, 7), (10, 15)], 4)
        self.assertEqual(batches, [[(0, 2), (5, 7)], [(10, 14)], [(14, 15)]])
        self.assertTrue(all(sum(b - a for a, b in batch) <= 4 for batch in batches))

        module, store, _ = self.fixture()
        streamed_l, streamed_s = [], []
        for l_tile, s_tile in iter_gpu_batches(store, batches, torch.device('cpu')):
            streamed_l.append(l_tile)
            streamed_s.append(s_tile)
        expected_idx = [0, 1, 5, 6, 10, 11, 12, 13, 14]
        torch.testing.assert_close(torch.cat(streamed_l, 0), store.latent[expected_idx], atol=0, rtol=0)
        torch.testing.assert_close(torch.cat(streamed_s, 0), store.shared[expected_idx], atol=0, rtol=0)

    @unittest.skipUnless(os.environ.get('KIMI_TEST_CUDA') == '1', 'GPU allocation required')
    @torch.inference_mode()
    def test_cuda_double_buffered_full_and_sparse_split_match_oracle(self):
        module, store, query = self.fixture()
        pinned = CpuLatents(29, module.kv_lora_rank, module.qk_rope_head_dim,
                            torch.float32, pin_memory=True)
        pinned.append(store.latent[None, None], store.shared[None, None])
        module_gpu = copy.deepcopy(module).cuda()
        query_gpu = query.cuda()
        expected_full = absorbed_decode(module, query, store, key_tile=5)
        for tile in (3, 7, 32):
            actual_abs = absorbed_decode(module_gpu, query_gpu, pinned, key_tile=tile).cpu()
            torch.testing.assert_close(actual_abs, expected_full, atol=2e-5, rtol=2e-4)
            for share in (0., .25, .5, 1.):
                actual_split = split_decode(module_gpu, query_gpu, pinned, key_tile=tile,
                                            cpu_share=share, cpu_key_tile=4).cpu()
                torch.testing.assert_close(actual_split, expected_full, atol=2e-5, rtol=2e-4)
        positions = torch.tensor([0, 1, 6, 8, 9, 13, 14, 15, 22, 28])
        expected_sparse = split_decode(module, query, store, key_tile=3, cpu_share=.4,
                                       selected_positions=positions)
        actual_sparse = split_decode(module_gpu, query_gpu, pinned, key_tile=3, cpu_share=.4,
                                     selected_positions=positions).cpu()
        torch.testing.assert_close(actual_sparse, expected_sparse, atol=2e-5, rtol=2e-4)


if __name__ == '__main__':
    unittest.main()
