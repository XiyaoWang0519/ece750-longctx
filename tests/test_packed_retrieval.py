"""Packed layout, LRU eviction, bounded allocations and retrieval semantic parity."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from kvoffload.retrieval import RetrievalConfig, RetrievalLayer
from kvoffload.cluster_cache import PackedRetrievalLayer, ClusterCache
from kvoffload.baselines import STATS


class PackedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        torch.set_num_threads(2)
        self.k = torch.randn(1, 2, 83, 8)
        self.v = torch.randn_like(self.k)
        self.q = torch.randn(1, 6, 1, 8)

    @torch.inference_mode()
    def test_layout_and_packed_parity_with_eviction(self):
        for compensate in (False, True):
            reference = RetrievalLayer(self.k, self.v, RetrievalConfig(.3, 8, 3, 2, 4), compensate)
            packed = [PackedRetrievalLayer(self.k, self.v,
                RetrievalConfig(.3, 8, 3, 2, 4, storage='packed', cache_tokens=c), compensate) for c in (0, 12, 256)]
            for layer in packed:
                self.assertIsNone(layer._k)
                self.assertIsNone(layer.heads)
                for h, head in enumerate(layer.packed):
                    _, _, sizes, assignment, mid = reference.heads[h]
                    for c in range(sizes.numel()):
                        lo, hi = head[3][c:c+2]
                        torch.testing.assert_close(head[4][lo:hi], self.k[0,h,mid[assignment==c]])
            for _ in range(8):
                q = torch.randn_like(self.q)
                kn, vn = torch.randn(1,2,1,8), torch.randn(1,2,1,8)
                reference.update(kn, vn)
                expected = reference.attend(q)
                for layer in packed:
                    layer.update(kn,vn)
                    torch.testing.assert_close(layer.attend(q), expected, atol=2e-6, rtol=2e-5)
                    for cache in layer.caches:
                        self.assertLessEqual(cache.tokens, cache.capacity)
                        self.assertEqual(cache.tokens, sum(k.shape[0] for k,v in cache.entries.values()))
                        for k,v in cache.entries.values():
                            self.assertEqual(k.untyped_storage().nbytes(), k.numel()*k.element_size())
                            self.assertEqual(v.untyped_storage().nbytes(), v.numel()*v.element_size())

    @torch.inference_mode()
    def test_cache_hits_reduce_payload_and_requests_do_not_change_output(self):
        layer = PackedRetrievalLayer(self.k,self.v,RetrievalConfig(.3,8,3,2,4,storage='packed',cache_tokens=256),True)
        STATS.clear(); cold=layer.attend(self.q); cold_bytes=STATS['transfer_bytes']
        STATS.clear(); warm=layer.attend(self.q)
        torch.testing.assert_close(warm,cold,atol=0,rtol=0)
        self.assertGreater(STATS['cache_hit_tokens'],0)
        self.assertEqual(STATS['cache_hit_tokens'],STATS['cache_request_tokens'])
        self.assertLess(STATS['transfer_bytes'],cold_bytes)
        self.assertEqual(STATS['transfer_bytes'],2*2*layer.tail_n*8*4)

    @torch.inference_mode()
    def test_full_budget_all_fixed_and_tail_growth(self):
        for n,sink in ((83,2),(3,4)):
            k,v=self.k[:,:,:n],self.v[:,:,:n]
            cfg=RetrievalConfig(1,8,3,sink,4,storage='packed',cache_tokens=12)
            layer=PackedRetrievalLayer(k,v,cfg,True)
            ks,vs=k.clone(),v.clone()
            for _ in range(270):
                kn,vn=torch.randn(1,2,1,8),torch.randn(1,2,1,8)
                layer.update(kn,vn);ks=torch.cat((ks,kn),2);vs=torch.cat((vs,vn),2)
            ref=torch.nn.functional.scaled_dot_product_attention(self.q,ks.repeat_interleave(3,1),vs.repeat_interleave(3,1)).transpose(1,2)
            torch.testing.assert_close(layer.attend(self.q),ref,atol=2e-6,rtol=2e-5)
            self.assertEqual(layer.get_seq_length(),n+270)

    def test_lru_eviction_bypass_and_held_hits(self):
        cache=ClusterCache(4)
        a=torch.ones(2,3);b=torch.full((2,3),2.)
        cache.put(1,a,a);cache.put(2,b,b)
        held=cache.get(1)
        cache.put(3,a*3,a*3)
        self.assertIsNone(cache.get(2));self.assertIsNotNone(cache.get(1))
        cache.put(4,torch.zeros(5,3),torch.zeros(5,3))
        self.assertNotIn(4,cache.entries)
        torch.testing.assert_close(held[0],a)
        cache.put(5,b,b);cache.put(6,b,b)
        torch.testing.assert_close(held[0],a)
        self.assertEqual(cache.tokens,4)


if __name__=='__main__':
    unittest.main()
