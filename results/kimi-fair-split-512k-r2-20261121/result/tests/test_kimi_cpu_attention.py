"""CPU correctness; set KIMI_TEST_CUDA=1 only inside a gpu-submit allocation."""
import math
import os
from types import SimpleNamespace
import unittest

import torch

from kvoffload.kimi_cpu_attention import (
    absorbed_partial, merge_partials, partition_positions, prepare_absorbed_query,
    project_latent_output, select_token_positions, validate_partition,
)


def oracle(ql, qs, latent, shared, keys, queries, scale):
    """Monolithic independent FP64 softmax, with an explicit empty-row rule."""
    scores = (ql.double() @ latent.double().T + qs.double() @ shared.double().T) * scale
    scores.masked_fill_(keys[None, None, :] > queries[None, :, None], -torch.inf)
    if not latent.shape[0]:
        return torch.zeros_like(ql, dtype=torch.float64), torch.full_like(ql[..., 0], -torch.inf)
    lse = torch.logsumexp(scores, -1)
    safe = torch.where(torch.isfinite(lse), lse, 0)
    return (scores - safe[..., None]).exp() @ latent.double(), lse


class CpuMlaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8027)
        torch.set_num_threads(2)

    def fixture(self, heads=3, dtype=torch.float32):
        ql = torch.randn(heads, 4, 5, dtype=torch.float32)
        qs = torch.randn(heads, 4, 3, dtype=torch.float32)
        # Non-contiguous input views exercise layout handling without hidden
        # assumptions that the selected cache was packed in advance.
        latent = torch.randn(19, 10).to(dtype)[:, ::2]
        shared = torch.randn(19, 6).to(dtype)[:, ::2]
        keys = torch.arange(19, dtype=torch.long) * 2 + 3
        queries = torch.tensor([0, 7, 22, 60])
        return ql, qs, latent, shared, keys, queries

    def test_partial_and_all_cpu_shares_match_fp64_oracle(self):
        for heads in (1, 3, 7):
            for dtype in (torch.float32, torch.bfloat16):
                args = self.fixture(heads, dtype)
                ql, qs, latent, shared, keys, queries = args
                expected, expected_lse = oracle(*args, .37)
                for share in (0., .05, .5, .95, 1.):
                    cpu, gpu = partition_positions(torch.arange(19), share)
                    parts = [absorbed_partial(ql, qs, latent[pos], shared[pos], keys[pos], queries,
                                              .37, key_tile=4) for pos in (cpu, gpu)]
                    output, lse = merge_partials(*parts[0], *parts[1])
                    torch.testing.assert_close(output.double(), expected, atol=1e-6, rtol=2e-5)
                    torch.testing.assert_close(lse.double(), expected_lse, atol=1e-6, rtol=2e-6)
                    self.assertEqual(output.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(output).all())
                    self.assertTrue(torch.isneginf(lse[:, 0]).all())
                    self.assertEqual(latent.dtype, dtype)

    def test_causal_absolute_positions_and_non_full_tiles(self):
        ql, qs, latent, shared, keys, queries = self.fixture()
        expected, expected_lse = oracle(ql, qs, latent, shared, keys, queries, .71)
        for tile in (1, 7, 19, 100):
            out, lse = absorbed_partial(ql, qs, latent, shared, keys, queries, .71, tile)
            torch.testing.assert_close(out.double(), expected, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(lse.double(), expected_lse, atol=2e-6, rtol=2e-6)

    def test_extreme_unequal_scores_stay_normalized_per_head(self):
        ql = torch.tensor([[[10000.]], [[-10000.]], [[0.]]])
        qs = torch.zeros(3, 1, 1)
        latent = torch.tensor([[-1.], [0.], [1.]])
        shared = torch.zeros(3, 1)
        args = (ql, qs, latent, shared, torch.arange(3), torch.tensor([2]), 1.)
        out, lse = absorbed_partial(*args, key_tile=1)
        expected, expected_lse = oracle(*args)
        torch.testing.assert_close(out.double(), expected, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(lse.double(), expected_lse, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(out[:, 0, 0], torch.tensor([1., -1., 0.]))

    def test_merge_extreme_lse_and_empty_rows(self):
        a, b = torch.tensor([[[1.]], [[2.]], [[float('nan')]], [[float('nan')]]]), torch.tensor([[[5.]], [[6.]], [[7.]], [[float('nan')]]])
        la = torch.tensor([[1e8], [-1e4], [-torch.inf], [-torch.inf]])
        lb = torch.tensor([[1e8], [1e4], [12.], [-torch.inf]])
        out, lse = merge_partials(a, la, b, lb)
        torch.testing.assert_close(out[:, 0, 0], torch.tensor([3., 6., 7., 0.]))
        self.assertTrue(torch.isneginf(lse[-1]).all())
        self.assertTrue(torch.isfinite(out).all())

    def test_projection_matches_expanded_high_precision_mla(self):
        for dtype in (torch.float32, torch.bfloat16):
            heads, rank, nope, rope, value_dim = 3, 5, 4, 2, 7
            module = SimpleNamespace(num_heads=heads, kv_lora_rank=rank, qk_nope_head_dim=nope,
                                     qk_rope_head_dim=rope, v_head_dim=value_dim,
                                     kv_b_proj=torch.nn.Linear(rank, heads * (nope + value_dim), bias=False).to(dtype))
            query = torch.randn(1, heads, 2, nope + rope).to(dtype)
            c, s = torch.randn(13, rank).to(dtype), torch.randn(13, rope).to(dtype)
            qp, kp = torch.tensor([8, 12]), torch.arange(13)
            ql, qs = prepare_absorbed_query(module, query)
            latent_out, _ = absorbed_partial(ql, qs, c, s, kp, qp, .4, 5)
            actual = project_latent_output(module, latent_out, torch.float32)
            weight = module.kv_b_proj.weight.double().reshape(heads, nope + value_dim, rank)
            expanded_key = torch.cat((torch.einsum('nr,hdr->hnd', c.double(), weight[:, :nope]),
                                      s.double()[None].expand(heads, -1, -1)), -1)
            expanded_value = torch.einsum('nr,hvr->hnv', c.double(), weight[:, nope:])
            scores = (query[0].double() @ expanded_key.transpose(1, 2)) * .4
            scores.masked_fill_(kp[None, None] > qp[None, :, None], -torch.inf)
            expected = (scores.softmax(-1) @ expanded_value).transpose(0, 1).reshape(1, 2, -1)
            torch.testing.assert_close(actual.double(), expected, atol=1e-6, rtol=2e-5)
            self.assertEqual(project_latent_output(module, latent_out, torch.bfloat16).dtype,
                             torch.bfloat16)
            self.assertEqual(module.kv_b_proj.weight.dtype, dtype)

    def test_selection_union_deduplicates_sinks_recent_and_partial_block(self):
        selected = select_token_positions(19, [0, 3, 3, 4], 4, sink_tokens=5, recent_tokens=6)
        torch.testing.assert_close(selected, torch.tensor([0, 1, 2, 3, 4, 12, 13, 14, 15, 16, 17, 18]))
        cpu, gpu = partition_positions(selected, .4)
        self.assertEqual(len(cpu), math.floor(len(selected) * .4))
        validate_partition(selected, cpu, gpu)
        torch.testing.assert_close(select_token_positions(3, [], 4, 20, 20), torch.arange(3))
        torch.testing.assert_close(select_token_positions(0, [], 4), torch.empty(0, dtype=torch.long))
        torch.testing.assert_close(select_token_positions(5, None, 4), torch.arange(5))

    def test_partition_rejects_overlap_missing_extra_and_duplicate(self):
        selected = torch.arange(5)
        for cpu, gpu in (([0, 1, 2], [2, 3, 4]), ([0, 1], [3, 4]),
                         ([0, 1], [2, 3, 4, 5]), ([0, 0], [1, 2, 3, 4])):
            with self.assertRaises(ValueError):
                validate_partition(selected, cpu, gpu)
        for share in (-.1, 1.1, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                partition_positions(selected, share)

    def test_bad_dimensions_positions_and_quantized_storage_rejected(self):
        args = list(self.fixture())
        changes = [(0, args[0][0]), (1, args[1][:, :, :1]), (2, args[2].to(torch.int8)),
                   (3, args[3][:-1]), (4, args[4].float()), (4, args[4].flip(0)),
                   (4, torch.zeros_like(args[4])), (5, torch.tensor([-1, 7, 22, 60]))]
        for index, value in changes:
            bad = args.copy()
            bad[index] = value
            with self.assertRaises(ValueError):
                absorbed_partial(*bad, scale=.5)
        for scale in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                absorbed_partial(*args, scale=scale)
        with self.assertRaises(ValueError):
            select_token_positions(19, [5], 4)
        with self.assertRaises(ValueError):
            select_token_positions(19, [1.5], 4)
        with self.assertRaises(ValueError):
            absorbed_partial(*args, scale=.5, key_tile=0)

    @unittest.skipUnless(os.environ.get('KIMI_TEST_CUDA') == '1',
                         'CUDA validation is opt-in and requires gpu-submit')
    def test_real_cpu_gpu_partition_merge_matches_cpu_and_fp64(self):
        args = self.fixture(heads=5, dtype=torch.bfloat16)
        ql, qs, latent, shared, keys, queries = args
        expected, expected_lse = oracle(*args, .37)
        for share in (0., .4, 1.):
            cpu, gpu = partition_positions(torch.arange(len(keys)), share)
            cpu_out, cpu_lse = absorbed_partial(ql, qs, latent[cpu], shared[cpu], keys[cpu], queries, .37, 4)
            gpu_out, gpu_lse = absorbed_partial(ql.cuda(), qs.cuda(), latent[gpu].cuda(), shared[gpu].cuda(),
                                                 keys[gpu].cuda(), queries.cuda(), .37, 7)
            out, lse = merge_partials(cpu_out.cuda(), cpu_lse.cuda(), gpu_out, gpu_lse)
            torch.testing.assert_close(out.cpu().double(), expected, atol=2e-6, rtol=3e-5)
            torch.testing.assert_close(lse.cpu().double(), expected_lse, atol=2e-6, rtol=3e-6)


if __name__ == '__main__':
    unittest.main()
