"""CPU correctness tests; no model downloads. Run: python tests/test_retrieval.py."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from kvoffload.retrieval import RetrievalConfig, RetrievalLayer, install_retrieval, reset_retrieval
from kvoffload.baselines import STATS
from cpu_gdn import force_cpu_gdn
force_cpu_gdn()


def dense(q, k, v):
    g = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(2)

    @torch.inference_mode()
    def test_full_budget_gqa_and_growth(self):
        k, v = torch.randn(1, 2, 47, 8), torch.randn(1, 2, 47, 8)
        for compensate in (False, True):
            layer = RetrievalLayer(k, v, RetrievalConfig(1, 8, 3, 2, 4), compensate)
            ks, vs = k.clone(), v.clone()
            for _ in range(4):
                kn, vn, q = torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8), torch.randn(1, 6, 1, 8)
                layer.update(kn, vn)
                ks, vs = torch.cat((ks, kn), 2), torch.cat((vs, vn), 2)
                STATS.clear()
                torch.testing.assert_close(layer.attend(q), dense(q, ks, vs), atol=2e-6, rtol=2e-5)
                self.assertEqual(STATS['selected_keys'], 2 * ks.shape[2])
                self.assertEqual(STATS['transfer_bytes'], 2 * ks.numel() * ks.element_size())

    @torch.inference_mode()
    def test_centroid_multiplicity_and_no_double_count(self):
        # One homogeneous key cluster: centroid representation must be EXACT even with varying V.
        # Fixed and generated keys differ and must be kept outside that approximation.
        k = torch.zeros(1, 1, 40, 4)
        k[:, :, :2] = 3
        k[:, :, -3:] = -2
        v = torch.randn_like(k)
        config = RetrievalConfig(.01, 128, 2, 2, 3)
        layer = RetrievalLayer(k, v, config, True)
        kn, vn, q = torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4), torch.randn(1, 3, 1, 4)
        layer.update(kn, vn)
        STATS.clear()
        result = layer.attend(q)
        torch.testing.assert_close(result, dense(q, torch.cat((k, kn), 2), torch.cat((v, vn), 2)), atol=1e-6, rtol=1e-5)
        self.assertEqual(STATS['selected_keys'], 6)  # fixed floor may exceed requested budget
        plain = RetrievalLayer(k, v, config, False)
        plain.update(kn, vn)
        self.assertGreater((plain.attend(q) - result).abs().max().item(), .001)

    @torch.inference_mode()
    def test_selected_and_tail_clusters_partition(self):
        # Three distinct, internally homogeneous clusters. At least one is retrieved and
        # at least one is approximated: the combined answer must equal dense attention.
        basis = torch.eye(3, 4) * 5
        k = basis.repeat_interleave(20, 0)[None, None]
        v = torch.randn_like(k)
        q = torch.tensor([[[[1., 0., 0., 0.]], [[0., 1., 0., 0.]]]])
        layer = RetrievalLayer(k, v, RetrievalConfig(.1, 20, 10, 0, 0, 7), True)
        cent, _, sizes, assignment, _ = layer.heads[0]
        self.assertEqual(int((sizes > 0).sum()), 3)
        STATS.clear()
        torch.testing.assert_close(layer.attend(q), dense(q, k, v), atol=1e-6, rtol=1e-5)
        self.assertGreater(STATS['selected_keys'], 0)
        self.assertLess(STATS['selected_keys'], 60)

    @torch.inference_mode()
    def test_all_fixed_and_invalid_config(self):
        k, v, q = torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4), torch.randn(1, 2, 1, 4)
        layer = RetrievalLayer(k, v, RetrievalConfig(.01, sink=4), True)
        torch.testing.assert_close(layer.attend(q), dense(q, k, v))
        for kw in ({'budget': 0}, {'budget': 1.1}, {'sink': -1}, {'iters': 0}):
            with self.assertRaises(ValueError):
                RetrievalConfig(**kw)

    @torch.inference_mode()
    def test_model_logits_and_hook_cleanup(self):
        from transformers import Qwen3_5ForCausalLM
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        cfg = Qwen3_5TextConfig(vocab_size=100, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16)
        cfg._attn_implementation = 'sdpa'
        model = Qwen3_5ForCausalLM(cfg).eval()
        ids = torch.randint(0, 100, (1, 30))
        def run(method, config=None):
            reset_retrieval(model)
            out = model(input_ids=ids, use_cache=True)
            cache = out.past_key_values
            if method:
                install_retrieval(model, cache, method, config or RetrievalConfig(1, 8, 2, 2, 4))
            results = []
            for _ in range(3):
                out = model(input_ids=out.logits[:, -1:].argmax(-1), past_key_values=cache, use_cache=True)
                results.append(out.logits[:, -1])
            reset_retrieval(model)
            return torch.stack(results)
        ref = run(None)
        for method in ('cluster', 'cluster_centroid'):
            torch.testing.assert_close(run(method), ref, atol=1e-5, rtol=1e-4)
        for capacity in (0, 12, 256):
            for method in ("cluster", "cluster_centroid"):
                config = RetrievalConfig(1, 8, 2, 2, 4, storage="packed", cache_tokens=capacity)
                torch.testing.assert_close(run(method, config), ref, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(run(None), ref)
        self.assertFalse(any(hasattr(m, '_retrieval') for m in model.modules()))
        # Exercise the public accuracy entry point on consecutive prompts and failure cleanup.
        from accuracy.ruler_lite import decode_greedy
        class Tokenizer:
            eos_token_id = -1
            def __call__(self, prompt, **kwargs):
                from types import SimpleNamespace
                return SimpleNamespace(input_ids=ids[:, :int(prompt)])
            def decode(self, tokens, **kwargs):
                return ','.join(str(int(t)) for t in tokens)
        tok = Tokenizer()
        config = RetrievalConfig(1, 8, 2, 2, 4)
        expected = decode_greedy(model, tok, '30', 4, 12, 'dense')
        for method in ('cluster', 'cluster_centroid', 'b3', 'dense'):
            self.assertEqual(decode_greedy(model, tok, '30', 4, 12, method, config), expected)
        from unittest.mock import patch
        import accuracy.ruler_lite as accuracy
        def fail_after_install(*args, **kwargs):
            install_retrieval(*args, **kwargs)
            raise RuntimeError('injected setup failure')
        with patch.object(accuracy, 'install_retrieval', side_effect=fail_after_install):
            with self.assertRaisesRegex(RuntimeError, 'injected'):
                decode_greedy(model, tok, '30', 4, 12, 'cluster', config)
        self.assertFalse(any(hasattr(m, '_retrieval') for m in model.modules()))
        self.assertEqual(decode_greedy(model, tok, '30', 4, 12, 'dense'), expected)
        # CPU integration of the speed entry point; mock ONLY CUDA accounting utilities.
        # This validates metric plumbing, not CUDA performance or the pinned-transfer path.
        import bench.run_decode as benchmark
        with patch.object(torch.cuda, 'reset_peak_memory_stats'), patch.object(torch.cuda, 'synchronize'), \
             patch.object(benchmark, 'peak_vram_gib', return_value=0.):
            measured = benchmark.run(model, ids, 12, 4, 'cluster_centroid', retrieval_config=config)
        self.assertGreater(measured['decode_step_ms'], 0)
        self.assertGreater(measured['decode_setup_ms'], 0)
        self.assertEqual(measured['selected_keys_pct'], 100.)
        self.assertGreater(measured['transfer_bytes'], 0)
        self.assertFalse(any(hasattr(m, '_retrieval') for m in model.modules()))



if __name__ == '__main__':
    unittest.main()
