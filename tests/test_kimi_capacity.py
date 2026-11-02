"""Meaningful CPU numerical checks for exact causal MLA offload and KDA state."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import KimiLinearConfig, KimiLinearForCausalLM
from transformers.cache_utils import DynamicCache

from kvoffload.kimi_capacity import CpuLatents, KimiCapacityOffload, install_reference_kda


class CapacityTests(unittest.TestCase):
    def setUp(self):
        install_reference_kda()
        torch.manual_seed(34)
        torch.set_num_threads(2)
        config = KimiLinearConfig(
            vocab_size=71, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=2, kv_lora_rank=12,
            qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8,
            linear_head_dim=8, linear_num_heads=2, linear_conv_kernel_dim=4,
            num_local_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
            pad_token_id=0, eos_token_id=1, bos_token_id=2,
        )
        config._attn_implementation = "eager"
        self.model = KimiLinearForCausalLM(config).float().eval()
        self.ids = torch.randint(3, 71, (1, 19))

    @torch.inference_mode()
    def test_chunked_prefill_and_decode_match_dense(self):
        dense = self.model(self.ids, use_cache=False).logits
        adapter = KimiCapacityOffload(self.model, capacity=19, query_tile=3, key_tile=4)
        cache = DynamicCache(config=self.model.config)
        pieces = []
        start = 0
        try:
            # Non-aligned chunk/key boundaries and single-token decode.
            for count in [5, 7, 4, 1, 1, 1]:
                part = self.model(self.ids[:, start:start+count], past_key_values=cache,
                                  attention_mask={"full_attention": None, "linear_attention": None},
                                  position_ids=torch.arange(start, start+count).view(1, -1),
                                  use_cache=True).logits
                pieces.append(part)
                start += count
            torch.testing.assert_close(torch.cat(pieces, dim=1), dense, atol=2e-5, rtol=2e-4)
            self.assertEqual(adapter.length, 19)
            self.assertEqual(adapter.stores[3].latent.device.type, "cpu")
            self.assertEqual(adapter.cpu_allocated_bytes, 19 * (12 + 4) * 4)
            self.assertTrue(cache.has_previous_state(0))
        finally:
            adapter.close()

    @torch.inference_mode()
    def test_append_capacity_fails_instead_of_dropping_tokens(self):
        store = CpuLatents(2, 3, 1, torch.float32)
        store.append(torch.ones(1, 1, 2, 3), torch.ones(1, 1, 2, 1))
        with self.assertRaises(ValueError):
            store.append(torch.ones(1, 1, 1, 3), torch.ones(1, 1, 1, 1))
        self.assertEqual(store.length, 2)

    @torch.inference_mode()
    def test_bf16_logits_match_without_quantizing_latent_kv(self):
        self.model.to(torch.bfloat16)
        dense = self.model(self.ids, use_cache=False).logits.float()
        adapter = KimiCapacityOffload(self.model, capacity=19, query_tile=3, key_tile=4)
        try:
            actual = self.model(self.ids, past_key_values=DynamicCache(config=self.model.config),
                                attention_mask={"full_attention": None, "linear_attention": None},
                                position_ids=torch.arange(19).view(1, -1), use_cache=True).logits.float()
            torch.testing.assert_close(actual, dense, atol=.01, rtol=.05)
            self.assertEqual(adapter.stores[3].latent.dtype, torch.bfloat16)
            self.assertEqual(adapter.stores[3].shared.dtype, torch.bfloat16)
        finally:
            adapter.close()

    @torch.inference_mode()
    def test_future_tokens_do_not_change_past_outputs(self):
        adapter = KimiCapacityOffload(self.model, capacity=19, query_tile=4, key_tile=3)
        try:
            def run(ids):
                adapter.clear()
                return self.model(ids, past_key_values=DynamicCache(config=self.model.config),
                                  attention_mask={"full_attention": None, "linear_attention": None},
                                  position_ids=torch.arange(ids.shape[1]).view(1, -1),
                                  use_cache=True).logits
            first = run(self.ids)
            changed = self.ids.clone()
            changed[:, 8:] = torch.randint(3, 71, changed[:, 8:].shape)
            second = run(changed)
            torch.testing.assert_close(first[:, :8], second[:, :8], atol=2e-6, rtol=2e-5)
        finally:
            adapter.close()


if __name__ == "__main__":
    unittest.main()
