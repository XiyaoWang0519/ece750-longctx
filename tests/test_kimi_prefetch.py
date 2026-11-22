import os
import copy
from types import SimpleNamespace
import unittest
import torch
from kvoffload.kimi_prefetch import first_gpu_tile,TileCache


class PrefetchTests(unittest.TestCase):
    def test_current_token_is_never_prefetched(self):
        for history in (0,15,16,31,32,4095,4096,1048544):
            for share in (0.,.125,.5,.875,1.):
                span=first_gpu_tile(history,share,16)
                if span:
                    self.assertEqual(span[0],int((history+1)*share))
                    self.assertEqual(span[1]-span[0],16)
                    self.assertLessEqual(span[1],history)
                else:self.assertGreater(int((history+1)*share)+16,history)

    @unittest.skipUnless(os.environ.get('KIMI_TEST_CUDA')=='1','GPU allocation required')
    def test_double_buffer_reuse_and_fallback(self):
        store=SimpleNamespace(latent=torch.randn(128,32).pin_memory(),shared=torch.randn(128,8).pin_memory())
        cache=TileCache(store,16,torch.device('cuda'))
        try:
            outputs=[]
            for step in range(20):
                start=(step%7)*16;cache.schedule(store,(start,start+16))
                for key in ('latent','shared'):
                    value=cache.read(store,key,slice(start,start+16))
                    outputs.append((value.clone(),getattr(store,key)[start:start+16].clone()))
                cache.finish()
            torch.cuda.synchronize()
            for actual,expected in outputs:self.assertTrue(torch.equal(actual.cpu(),expected))
            self.assertTrue(torch.equal(cache.read(store,'latent',slice(1,3)),store.latent[1:3]))
            self.assertEqual(cache.stats['hits'],20)
            self.assertEqual(cache.stats['hit_bytes'],cache.stats['prefetch_bytes'])
        finally:cache.close()

    @unittest.skipUnless(os.environ.get('KIMI_TEST_CUDA')=='1','GPU allocation required')
    @torch.inference_mode()
    def test_real_layer_hooks_preserve_logits_across_resets(self):
        from bench.kimi_capacity_probe import tiny_model
        from kvoffload.kimi_capacity import KimiCapacityOffload,install_reference_kda
        from kvoffload.kimi_prefetch import FullHistoryPrefetch
        from transformers.cache_utils import DynamicCache
        install_reference_kda();torch.manual_seed(482)
        model=tiny_model().eval().cuda();ids=torch.randint(3,model.config.vocab_size,(1,40),device='cuda')
        adapter=KimiCapacityOffload(model,40,query_tile=8,key_tile=8,decode_backend='split',decode_key_tile=4)
        cache=DynamicCache(config=model.config)
        try:
            model(ids[:,:32],past_key_values=cache,use_cache=True,position_ids=torch.arange(32,device='cuda')[None],
                  attention_mask={'full_attention':None,'linear_attention':None})
            frozen=copy.deepcopy(cache)
            for share in (0.,.125,.5,.875,1.):
                adapter.split_cpu_share=share
                expected=None
                for enable in (False,True,True):
                    cache=copy.deepcopy(frozen)
                    for store in adapter.stores.values():store.length=32
                    prefetch=FullHistoryPrefetch(adapter) if enable else None
                    try:
                        values=[]
                        for step in range(32,40):
                            values.append(model(ids[:,step:step+1],past_key_values=cache,use_cache=True,
                                position_ids=torch.tensor([[step]],device='cuda'),
                                attention_mask={'full_attention':None,'linear_attention':None}).logits)
                        actual=torch.cat(values,1)
                        if expected is None:expected=actual.clone()
                        else:self.assertTrue(torch.equal(actual,expected))
                        if prefetch and share==0.:
                            self.assertGreater(sum(c.stats['hits'] for c in prefetch.caches.values()),0)
                    finally:
                        if prefetch:prefetch.close()
        finally:adapter.close()
