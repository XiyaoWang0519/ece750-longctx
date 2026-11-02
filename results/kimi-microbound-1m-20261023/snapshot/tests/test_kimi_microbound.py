import unittest
import torch
from test_kimi_selective import SelectiveTests
from kvoffload.kimi_microbound import MicroBoundSelector
from kvoffload.kimi_latent import absorbed_decode


class MicroBoundTests(SelectiveTests):
    def build(self,fraction=.3):
        store,_,q,c,s=self.fixture(fraction)
        selector=MicroBoundSelector(40,block_size=4,micro_size=2,fraction=fraction,sink_blocks=1,recent_blocks=1)
        selector.observe(self.m,store,c,s,0)
        return store,selector,q,c,s

    @torch.inference_mode()
    def test_bound_covers_actual_scores_and_tightens_coarse(self):
        store,sel,q,c,s=self.build();m=self.m
        scores=sel.fine_scores(m,q,store)
        rank=m.kv_lora_rank;w=m.kv_b_proj.weight.view(m.num_heads,m.qk_nope_head_dim+m.v_head_dim,rank)
        qq=q[0,:,0];lq=torch.bmm(qq[:,None,:m.qk_nope_head_dim],w[:,:m.qk_nope_head_dim]).squeeze(1)
        qi=torch.cat((lq,qq[:,m.qk_nope_head_dim:]),-1);data=torch.cat((c[0,0],s[0,0]),-1)
        st=sel.states[m.layer_idx]
        coarse=(qi.clamp_min(0)@st['hi'][:10].T+qi.clamp_max(0)@st['lo'][:10].T)*m.scaling
        for b in range(10):
            true=(qi@data[b*4:min(37,(b+1)*4)].T).amax(-1)*m.scaling
            self.assertTrue(torch.all(scores[:,b]>=true-1e-5))
        self.assertTrue(torch.all(scores<=coarse+1e-5))
        self.assertTrue(torch.any(scores<coarse-1e-4))

    @torch.inference_mode()
    def test_full_budget_and_partial_restore(self):
        store,sel,q,c,s=self.build(1.)
        torch.testing.assert_close(sel.decode(self.m,q,store),absorbed_decode(self.m,q,store),rtol=0,atol=0)
        snap=sel.snapshot();ids=sel.select_blocks(self.m,q,store)
        store.append(c[:,:,:2],s[:,:,:2]);sel.observe(self.m,store,c[:,:,:2],s[:,:,:2],37)
        sel.restore(snap);store.length=37
        self.assertEqual(sel.select_blocks(self.m,q,store),ids)
        self.assertEqual(sel.micro.states[self.m.layer_idx]['length'],37)

    @torch.inference_mode()
    def test_same_budget_old_mode_and_no_target_argument(self):
        store,sel,q,c,s=self.build();sel.mode='old'
        from kvoffload.kimi_selective import SharedBlockSelector
        old=SharedBlockSelector(40,block_size=4,fraction=.3,sink_blocks=1,recent_blocks=1);old.observe(self.m,store,c,s,0)
        self.assertEqual(sel.select_blocks(self.m,q,store),old.select_blocks(self.m,q,store))
        sel.mode='fine';ids=sel.select_blocks(self.m,q,store)
        self.assertEqual(len(ids),3);self.assertIn(0,ids);self.assertIn(9,ids)
