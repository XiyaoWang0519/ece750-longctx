"""Real pinned-CPU to CUDA retrieval smoke test. Requires an idle CUDA device."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from kvoffload.retrieval import RetrievalConfig, RetrievalLayer
from kvoffload.cluster_cache import PackedRetrievalLayer
from kvoffload.baselines import STATS


@torch.inference_mode()
def main():
    torch.manual_seed(19)
    k = torch.randn(1, 2, 128, 64, device='cuda', dtype=torch.float16)
    v = torch.randn_like(k)
    q = torch.randn(1, 6, 1, 64, device='cuda', dtype=torch.float16)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(3, 1), v.repeat_interleave(3, 1)).transpose(1, 2)
    for compensate in (False, True):
        layer = RetrievalLayer(k, v, RetrievalConfig(1, 16, 3), compensate)
        got = layer.attend(q)
        torch.testing.assert_close(got, ref, atol=.002, rtol=.005)
        sparse = RetrievalLayer(k, v, RetrievalConfig(.05, 16, 3), compensate)
        sparse.update(k[:, :, :1], v[:, :, :1])
        assert torch.isfinite(sparse.attend(q)).all(), 'nonfinite sparse CUDA attention'
    for compensate in (False, True):
        indexed = RetrievalLayer(k, v, RetrievalConfig(.2, 16, 3, 2, 4), compensate)
        expected = indexed.attend(q)
        for capacity in (0, 12, 256):
            packed = PackedRetrievalLayer(k, v,
                RetrievalConfig(.2, 16, 3, 2, 4, storage='packed', cache_tokens=capacity), compensate)
            STATS.clear()
            cold = packed.attend(q)
            cold_bytes = STATS['transfer_bytes']
            torch.testing.assert_close(cold, expected, atol=.002, rtol=.005)
            STATS.clear()
            warm = packed.attend(q)
            torch.testing.assert_close(warm, expected, atol=.002, rtol=.005)
            if capacity == 256:
                assert STATS['cache_hit_tokens'] > 0
                assert STATS['transfer_bytes'] < cold_bytes
            assert all(cache.tokens <= capacity for cache in packed.caches)
    print('CUDA packed layout / bounded LRU / cache-hit payload reduction: PASS')
    print('CUDA pinned retrieval / full-budget parity / sparse centroid smoke: PASS')


if __name__ == '__main__':
    main()
