import unittest
import torch
from bench.kimi_capacity_probe import tiny_model
from bench.kimi_expanded_prefill import restore_prefill,continuation
from bench.kimi_sim_frozen import freeze_prefix,tree_hashes
from kvoffload.kimi_capacity import KimiCapacityOffload,install_reference_kda
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from transformers.cache_utils import DynamicCache


class PrefillRestoreTests(unittest.TestCase):
    @torch.inference_mode()
    def test_empty_snapshot_replays_with_reserved_capacity(self):
        from types import SimpleNamespace
        from bench import kimi_expanded_prefill as runner
        torch.set_num_threads(1);torch.manual_seed(492);install_reference_kda();model=tiny_model().eval()
        ids=torch.randint(3,model.config.vocab_size,(1,32))
        snapshot=runner.freeze_prefix(DynamicCache(config=model.config),SimpleNamespace(stores={}),
                                     SimpleNamespace(cpu_states={}),ids,0)
        for capacity in (32,512):
            selector=CapacityMicroBoundSelector(capacity,fraction=.1)
            adapter=KimiCapacityOffload(model,capacity,query_tile=4,key_tile=8,selector=selector)
            try:
                values=[]
                for repeat in range(2):
                    cache=restore_prefill(snapshot,model,adapter,selector,'cpu')
                    values.append(model(ids,past_key_values=cache,use_cache=True,
                        position_ids=torch.arange(32)[None],
                        attention_mask={'full_attention':None,'linear_attention':None}).logits)
                    self.assertEqual(adapter.length,32)
                    self.assertTrue(all(s['lo'].shape[0]==(capacity+15)//16 for s in selector.cpu_states.values()))
                self.assertTrue(torch.equal(*values))
            finally:adapter.close()

    @torch.inference_mode()
    def test_cpu_index_rebuilt_after_promoted_previous_iteration(self):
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
            selector.promote('cpu')
            cache=restore_prefill(frozen,model,adapter,selector,'cpu')
            self.assertFalse(selector.device_index)
            actual=forward(32,56,cache)
            self.assertTrue(torch.equal(expected,actual))
            self.assertEqual(tree_hashes(frozen),hashes)
            self.assertEqual(adapter.length,56)
            self.assertTrue(all(s['length']==56 for s in selector.cpu_states.values()))
            first_index=tree_hashes(selector.cpu_states)
            selector.promote('cpu')
            cache=restore_prefill(frozen,model,adapter,selector,'cpu')
            self.assertTrue(torch.equal(expected,forward(32,56,cache)))
            self.assertEqual(first_index,tree_hashes(selector.cpu_states))
        finally:adapter.close()

    def test_real_continuation_and_legacy_character_cut(self):
        stream=torch.arange(1000)
        saved=stream[123:355].clone();saved[0]=-1
        values,offset=continuation(dict(n=200,ids=saved[None]),stream,128)
        self.assertEqual(offset,123);self.assertEqual(values,list(range(323,451)))
        saved[90]=-9
        with self.assertRaisesRegex(ValueError,'does not match'):
            continuation(dict(n=200,ids=saved[None]),stream,128)
