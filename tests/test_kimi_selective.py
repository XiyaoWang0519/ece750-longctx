import copy
from types import SimpleNamespace
import unittest
import torch
from bench.kimi_capacity_probe import tiny_model
from kvoffload.kimi_capacity import CpuLatents, install_reference_kda, KimiCapacityOffload
from kvoffload.kimi_latent import absorbed_decode
from kvoffload.kimi_selective import SharedBlockSelector
from accuracy.kimi_protocol import stop_token_ids, score_code
from transformers.cache_utils import DynamicCache


class SelectiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(61)
        install_reference_kda()
        self.model=tiny_model().float().eval()
        self.m=self.model.model.layers[3].self_attn

    def fixture(self, fraction):
        m=self.m
        c=torch.randn(1,1,37,m.kv_lora_rank)
        s=torch.randn(1,1,37,m.qk_rope_head_dim)
        store=CpuLatents(40,m.kv_lora_rank,m.qk_rope_head_dim,c.dtype)
        selector=SharedBlockSelector(40,block_size=4,fraction=fraction,sink_blocks=1,recent_blocks=1)
        for left,right in ((0,7),(7,25),(25,37)):
            store.append(c[:,:,left:right],s[:,:,left:right])
            selector.observe(m,store,c[:,:,left:right],s[:,:,left:right],left)
        query=torch.randn(1,m.num_heads,1,m.qk_head_dim)
        return store,selector,query,c,s

    @torch.inference_mode()
    def test_full_budget_matches_dense_absorbed(self):
        store,selector,q,c,s=self.fixture(1)
        actual=selector.decode(self.m,q,store,key_tile=5)
        torch.testing.assert_close(actual,absorbed_decode(self.m,q,store,key_tile=5),rtol=0,atol=0)

    @torch.inference_mode()
    def test_selected_attention_and_payload_are_true_shared_subset(self):
        store,selector,q,c,s=self.fixture(.3)
        ids=selector.select_blocks(self.m,q,store)
        self.assertEqual(len(ids),3)
        self.assertIn(0,ids);self.assertIn(9,ids)
        selected=selector.gather(self.m,store,ids)
        positions=[i for b in ids for i in range(b*4,min(37,(b+1)*4))]
        torch.testing.assert_close(selected.latent,c[0,0,positions])
        torch.testing.assert_close(selected.shared,s[0,0,positions])
        actual=selector.decode(self.m,q,store,key_tile=5)
        expected=absorbed_decode(self.m,q,selected,key_tile=5)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertEqual(selector.metrics['selected_tokens'],len(positions))
        self.assertEqual(selector.metrics['kv_h2d_bytes'],len(positions)*(c.shape[-1]+s.shape[-1])*4)
        self.assertLess(selector.metrics['kv_h2d_bytes'],selector.metrics['full_kv_h2d_bytes'])

    def test_partial_block_append_and_restore_preserve_prefix_bounds(self):
        store,selector,q,c,s=self.fixture(.3)
        snap=selector.snapshot()
        st=selector.states[self.m.layer_idx]
        data=torch.cat((c[0,0],s[0,0]),-1)
        for b in range(10):
            chunk=data[b*4:min(37,(b+1)*4)]
            torch.testing.assert_close(st['lo'][b],chunk.amin(0))
            torch.testing.assert_close(st['hi'][b],chunk.amax(0))
        store.append(c[:,:,:2]*100,s[:,:,:2]*100)
        selector.observe(self.m,store,c[:,:,:2]*100,s[:,:,:2]*100,37)
        selector.restore(snap);store.length=37
        torch.testing.assert_close(st['lo'],snap[self.m.layer_idx]['lo'])
        torch.testing.assert_close(st['hi'],snap[self.m.layer_idx]['hi'])
        self.assertEqual(st['length'],37)

    @torch.inference_mode()
    def test_adapter_single_token_updates_index_and_snapshot_resets_kda(self):
        selector=SharedBlockSelector(25,block_size=4,fraction=.5)
        adapter=KimiCapacityOffload(self.model,25,key_tile=5,decode_backend='absorbed',selector=selector)
        ids=torch.randint(3,self.model.config.vocab_size,(1,25))
        cache=DynamicCache(config=self.model.config)
        try:
            self.model(ids[:,:24],past_key_values=cache,use_cache=True,position_ids=torch.arange(24)[None],attention_mask={'full_attention':None,'linear_attention':None})
            saved=copy.deepcopy(cache);snap=selector.snapshot();outs=[]
            for backend in ('selected','absorbed','selected'):
                cache=copy.deepcopy(saved);selector.restore(snap)
                for st in adapter.stores.values():st.length=24
                adapter.decode_backend=backend
                outs.append(self.model(ids[:,24:],past_key_values=cache,use_cache=True,position_ids=torch.tensor([[24]]),attention_mask={'full_attention':None,'linear_attention':None}).logits)
            torch.testing.assert_close(outs[0],outs[2],rtol=0,atol=0)
            self.assertEqual(selector.states[3]['length'],25)
        finally:adapter.close()

    def test_chat_stop_includes_actual_template_marker_and_multicode_fails(self):
        tok=SimpleNamespace(eos_token_id=1,all_special_tokens=['<|im_end|>'],convert_tokens_to_ids=lambda _:7)
        self.assertEqual(stop_token_ids(tok,SimpleNamespace(eos_token_id=[2,3])),{1,2,3,7})
        self.assertTrue(score_code('Answer:1234567','1234567')['correct'])
        self.assertFalse(score_code('1234567 or7654321','1234567')['correct'])


if __name__=='__main__':unittest.main()
