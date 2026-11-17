import unittest
import torch
from bench.kimi_capacity_probe import tiny_model
from bench.kimi_expanded_capture import restore_capture_snapshot
from bench.kimi_sim_frozen import freeze_prefix,tree_hashes
from kvoffload.kimi_capacity import KimiCapacityOffload,install_reference_kda
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from transformers.cache_utils import DynamicCache


class CaptureResumeTests(unittest.TestCase):
    @torch.inference_mode()
    def test_resumed_multitoken_prefill_matches_uninterrupted(self):
        torch.set_num_threads(1);torch.manual_seed(491);install_reference_kda();model=tiny_model().eval()
        ids=torch.randint(3,model.config.vocab_size,(1,56))
        selector=CapacityMicroBoundSelector(56,fraction=.1)
        adapter=KimiCapacityOffload(model,56,query_tile=4,key_tile=8,selector=selector)
        def forward(a,b,cache):
            return model(ids[:,a:b],past_key_values=cache,use_cache=True,
                position_ids=torch.arange(a,b)[None],attention_mask={'full_attention':None,'linear_attention':None}).logits
        try:
            cache=DynamicCache(config=model.config);forward(0,32,cache)
            frozen=freeze_prefix(cache,adapter,selector,ids,32);hashes=tree_hashes(frozen)
            expected=forward(32,56,cache).clone()
            adapter.clear()
            cache=restore_capture_snapshot(frozen,model,adapter,selector,'cpu')
            actual=forward(32,56,cache)
            self.assertTrue(torch.equal(expected,actual))
            self.assertEqual(tree_hashes(frozen),hashes)
            self.assertEqual(adapter.length,56)
        finally:adapter.close()
