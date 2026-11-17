import unittest
from types import SimpleNamespace
import torch
from bench.kimi_prefill_factorial import reduce_parts, factorial_attention
from kvoffload.kimi_capacity import exact_mla_attention

class FactorialTests(unittest.TestCase):
    def test_merge_matches_high_precision_weighted_oracle(self):
        torch.manual_seed(4)
        parts=[]
        for offset in (-30.,0.,20.):
            item=(torch.randn(1,2,5,3),torch.randn(1,2,5)+offset)
            parts.append((item,item))
        ls=torch.stack([p[0][1].double() for p in parts])
        out=torch.stack([p[0][0].double() for p in parts])
        oracle=(ls.softmax(0)[...,None]*out).sum(0)
        for merge in ('lse','max'):
            torch.testing.assert_close(reduce_parts(parts,merge=merge).double(),oracle,atol=2e-6,rtol=2e-6)
    def test_all_factorial_cells_match_full_causal_attention(self):
        torch.manual_seed(7)
        k,v=torch.randn(13,4),torch.randn(13,3)
        module=SimpleNamespace(num_heads=1,v_head_dim=3,scaling=.5,
                               expand_kv=lambda latent,shared:(latent,shared))
        store=SimpleNamespace(latent=k,shared=v,length=13)
        q=torch.randn(1,1,5,4)
        ref=exact_mla_attention(module,q,store,8,5,4)
        for boundary in ('lse','max'):
            for merge in ('lse','max'):
                out=factorial_attention(module,q,store,8,5,4,boundary=boundary,merge=merge)
                torch.testing.assert_close(out,ref,atol=2e-6,rtol=2e-6)
    def test_merge_ignores_empty_partial(self):
        a=(torch.zeros(1,1,2,3),torch.full((1,1,2),-torch.inf))
        b=(torch.ones(1,1,2,3),torch.zeros(1,1,2))
        for merge in ('lse','max'):
            torch.testing.assert_close(reduce_parts([(a,a),(b,b)],merge=merge),b[0])

if __name__=='__main__': unittest.main()
