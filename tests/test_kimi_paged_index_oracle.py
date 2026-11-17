from types import SimpleNamespace
import unittest
import torch
from bench.kimi_paged_index_oracle import PagedFP32IndexOracle
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector


class PagedOracleTests(unittest.TestCase):
    def test_cpu_update_and_scoring_match_device_index(self):
        torch.manual_seed(21)
        module=SimpleNamespace(layer_idx=0,num_heads=2,kv_lora_rank=8,qk_nope_head_dim=4,
            qk_rope_head_dim=2,v_head_dim=4,scaling=.25,kv_b_proj=torch.nn.Linear(8,16,bias=False).bfloat16())
        base=CapacityMicroBoundSelector(96,fraction=.1);paged=PagedFP32IndexOracle(96,fraction=.1)
        data=torch.randn(96,10).bfloat16();bounds=data[:80].float().reshape(5,16,10)
        lo=torch.cat((bounds.amin(1),torch.full((1,10),torch.inf)));hi=torch.cat((bounds.amax(1),torch.full((1,10),-torch.inf)))
        for selector in (base,paged):
            selector.cpu_states={0:dict(lo=lo.clone(),hi=hi.clone(),length=80)};selector.promote('cpu')
        store=SimpleNamespace(length=80,latent=data[:,:8],shared=data[:,8:]);query=torch.randn(1,2,1,6).bfloat16()
        for n in range(80,96):
            self.assertTrue(torch.equal(base.fine_scores(module,query,store),paged.fine_scores(module,query,store)))
            self.assertEqual(base.select_blocks(module,query,store),paged.select_blocks(module,query,store))
            store.length=n+1
            for selector in (base,paged):selector.observe(module,store,data[n:n+1,:8][None,None],data[n:n+1,8:][None,None],n)
            self.assertFalse(paged.micro.states)
        with self.assertRaisesRegex(RuntimeError,'fresh CPU'):paged.restore_device_index()
