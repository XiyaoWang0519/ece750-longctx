import os
from types import SimpleNamespace
import unittest
import torch
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from kvoffload.kimi_compact_index import CompactCapacityMicroBoundSelector


class CompactIndexTests(unittest.TestCase):
    def check_device(self,device):
        torch.manual_seed(19)
        module=SimpleNamespace(layer_idx=3,num_heads=2,kv_lora_rank=8,qk_nope_head_dim=4,
                               qk_rope_head_dim=2,v_head_dim=4,scaling=.25,
                               kv_b_proj=torch.nn.Linear(8,16,bias=False).to(device=device,dtype=torch.bfloat16))
        base=CapacityMicroBoundSelector(96,fraction=.1);compact=CompactCapacityMicroBoundSelector(96,fraction=.1)
        values=torch.randn(6,16,10).bfloat16().float()
        state=dict(lo=values.amin(1),hi=values.amax(1),length=80)
        for selector in (base,compact):
            selector.cpu_states={3:{k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in state.items()}}
            selector.promote(device)
        self.assertEqual(compact.index_bytes,base.index_bytes//2)
        self.assertEqual(compact.upload_bytes,compact.index_bytes)
        query=torch.randn(1,2,1,6,device=device).bfloat16();store=SimpleNamespace(length=80)
        for step in range(12):
            self.assertTrue(torch.equal(base.fine_scores(module,query,store),compact.fine_scores(module,query,store)))
            self.assertEqual(base.select_blocks(module,query,store),compact.select_blocks(module,query,store))
            latent=torch.randn(1,1,1,8,device=device).bfloat16();shared=torch.randn(1,1,1,2,device=device).bfloat16()
            for selector in (base,compact):selector.observe(module,store,latent,shared,80+step)
            store.length+=1
        for selector in (base,compact):selector.restore_device_index()
        store.length=80
        self.assertTrue(torch.equal(base.fine_scores(module,query,store),compact.fine_scores(module,query,store)))

    def test_cpu_exact_scores_append_and_restore(self):self.check_device('cpu')

    @unittest.skipUnless(os.environ.get('KIMI_TEST_CUDA')=='1','explicit CUDA allocation required')
    def test_cuda_exact_scores_append_and_restore(self):self.check_device('cuda')

    def test_rejects_lossy_input(self):
        selector=CompactCapacityMicroBoundSelector(16)
        selector.cpu_states={0:dict(lo=torch.tensor([[.1234567]]),hi=torch.ones(1,1),length=1)}
        with self.assertRaisesRegex(ValueError,'exactly representable'):selector.promote('cpu')

    @unittest.skipUnless(os.environ.get('KIMI_TEST_CUDA')=='1','explicit CUDA allocation required')
    def test_cuda_1m_score_geometry_is_bit_exact(self):
        torch.manual_seed(813)
        module=SimpleNamespace(layer_idx=0,num_heads=32,kv_lora_rank=512,qk_nope_head_dim=128,
                               qk_rope_head_dim=64,v_head_dim=128,scaling=.072,
                               kv_b_proj=torch.nn.Linear(512,8192,bias=False).cuda().bfloat16())
        base=CapacityMicroBoundSelector(1048576,fraction=.1);compact=CompactCapacityMicroBoundSelector(1048576,fraction=.1)
        bounds=torch.randn(65536,576).abs().bfloat16().float()
        for selector in (base,compact):
            selector.cpu_states={0:dict(lo=-bounds,hi=bounds,length=1048544)};selector.promote('cuda')
        query=torch.randn(1,32,1,192,device='cuda').bfloat16()
        for length in (1048544,1048545,1048561,1048576):
            store=SimpleNamespace(length=length)
            for selector in (base,compact):selector.micro.states[0]['length']=length
            self.assertTrue(torch.equal(base.fine_scores(module,query,store),compact.fine_scores(module,query,store)))
            self.assertEqual(base.select_blocks(module,query,store),compact.select_blocks(module,query,store))
