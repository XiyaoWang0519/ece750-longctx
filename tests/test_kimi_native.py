import unittest

import torch

from bench.kimi_cpu_kernel_probe import check_round
from kvoffload.kimi_cpu_attention import prepare_absorbed_query
from kvoffload.kimi_latent import absorbed_decode
from kvoffload.kimi_microbound import MicroBoundSelector
from kvoffload.kimi_native import NativeCpuKernel
from kvoffload.kimi_split import SplitCPUWorker, _OnlineSoftmax, split_decode
from tests import test_kimi_split


def problem(heads=32, rank=64, shared=16, tokens=1000, seed=750):
    generator = torch.Generator().manual_seed(seed)
    ql = torch.randn(heads, 1, rank, generator=generator)*.4
    qs = torch.randn(heads, 1, shared, generator=generator)*.4
    latent = torch.randn(tokens, rank, generator=generator).bfloat16()
    keys = torch.randn(tokens, shared, generator=generator).bfloat16()
    return ql, qs, latent, keys


def oracle(ql, qs, latent, shared, scale):
    """FP64 softmax over the stored BF16 values."""
    c, s = latent.double(), shared.double()
    scores = (ql[:, 0].double() @ c.T + qs[:, 0].double() @ s.T)*scale
    lse = scores.logsumexp(-1, keepdim=True)
    return ((scores - lse).exp() @ c).unsqueeze(1), lse


def native(kernel, ql, qs, latent, shared, scale, pieces=1):
    state = kernel.softmax(ql, qs, scale)
    for piece, keys in zip(latent.chunk(pieces), shared.chunk(pieces)):
        state.update(piece, keys)
    return state.finish()


class NativeKernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_matches_fp64_oracle(self):
        for heads, rank, shared, tokens, chunk in ((32, 64, 16, 1000, 256), (3, 17, 5, 41, 7),
                                                   (17, 33, 64, 300, 1), (32, 512, 64, 300, 256)):
            ql, qs, latent, keys = problem(heads, rank, shared, tokens)
            kernel = NativeCpuKernel(2, chunk=chunk)
            try:
                output, lse = native(kernel, ql, qs, latent, keys, .25, pieces=3)
            finally:
                kernel.close()
            expected, expected_lse = oracle(ql, qs, latent, keys, .25)
            self.assertEqual(output.shape, (heads, 1, rank))
            self.assertLess(float((output.double() - expected).norm()/expected.norm()), 2e-6)
            self.assertLess(float((lse.double() - expected_lse).abs().max()), 2e-5)

    @torch.inference_mode()
    def test_result_is_identical_for_any_thread_count(self):
        ql, qs, latent, keys = problem()
        results = []
        for threads in (1, 2, 3, 6):
            kernel = NativeCpuKernel(threads, chunk=64)
            try:
                for _ in range(5):
                    results.append(native(kernel, ql, qs, latent, keys, .25, pieces=4))
            finally:
                kernel.close()
        for output, lse in results[1:]:
            self.assertTrue(torch.equal(output, results[0][0]))
            self.assertTrue(torch.equal(lse, results[0][1]))

    @torch.inference_mode()
    def test_update_longer_than_one_window(self):
        ql, qs, latent, keys = problem(tokens=1000)
        kernel = NativeCpuKernel(3, chunk=4)
        try:
            output, lse = native(kernel, ql, qs, latent, keys, .25)
        finally:
            kernel.close()
        expected, expected_lse = oracle(ql, qs, latent, keys, .25)
        self.assertLess(float((output.double() - expected).norm()/expected.norm()), 2e-6)
        self.assertLess(float((lse.double() - expected_lse).abs().max()), 2e-5)

    @torch.inference_mode()
    def test_extreme_scores_keep_the_dominant_token(self):
        ql, qs, latent, keys = problem(heads=4, rank=8, shared=4, tokens=40)
        latent[17] = (ql[:, 0].sum(0).sign()*100).bfloat16()
        kernel = NativeCpuKernel(2, chunk=8)
        try:
            output, lse = native(kernel, ql, qs, latent, keys, 1.)
        finally:
            kernel.close()
        expected, expected_lse = oracle(ql, qs, latent, keys, 1.)
        self.assertTrue(output.isfinite().all())
        self.assertLess(float((output.double() - expected).norm()/expected.norm()), 2e-6)
        self.assertLess(float(((lse.double() - expected_lse)/expected_lse.abs().clamp_min(1)).abs().max()), 2e-6)

    @torch.inference_mode()
    def test_empty_invalid_and_reuse(self):
        ql, qs, latent, keys = problem(heads=3, rank=8, shared=4, tokens=20)
        kernel = NativeCpuKernel(2, chunk=4)
        try:
            output, lse = kernel.softmax(ql, qs, 1.).finish()
            self.assertTrue((output == 0).all())
            self.assertTrue(torch.isneginf(lse).all())
            broken = latent.clone()
            broken[5, 2] = torch.nan
            with self.assertRaisesRegex(RuntimeError, 'non-finite'):
                kernel.softmax(ql, qs, 1.).update(broken, keys)
            with self.assertRaises(ValueError):
                kernel.softmax(ql, qs, 1.).update(latent.float(), keys.float())
            with self.assertRaises(ValueError):
                kernel.softmax(ql, qs, 1.).update(latent[:, :4], keys)
            first = native(kernel, ql, qs, latent, keys, 1.)
            other = problem(heads=5, rank=9, shared=3, tokens=11)
            native(kernel, *other, 1.)
            second = native(kernel, ql, qs, latent, keys, 1.)
            self.assertTrue(torch.equal(first[0], second[0]))
            self.assertTrue(torch.equal(first[1], second[1]))
        finally:
            kernel.close()
        kernel.close()

    @torch.inference_mode()
    def test_stale_state_cannot_reach_the_kernel(self):
        ql, qs, latent, keys = problem(heads=3, rank=8, shared=4, tokens=20)
        larger = problem(heads=5, rank=16, shared=4, tokens=20)
        kernel = NativeCpuKernel(2, chunk=4)
        try:
            stale = kernel.softmax(ql, qs, 1.)
            stale.update(latent, keys)
            current = kernel.softmax(larger[0], larger[1], 1.)
            with self.assertRaisesRegex(RuntimeError, 'stale'):
                stale.finish()
            with self.assertRaisesRegex(RuntimeError, 'stale'):
                stale.update(latent, keys)
            current.update(larger[2], larger[3])
            self.assertEqual(current.finish()[0].shape, (5, 1, 16))
        finally:
            kernel.close()

    @torch.inference_mode()
    def test_failed_update_cannot_return_a_partial(self):
        ql, qs, latent, keys = problem(heads=3, rank=8, shared=4, tokens=33)
        latent[32, 0] = torch.nan
        kernel = NativeCpuKernel(1, chunk=1)
        try:
            state = kernel.softmax(ql, qs, 1.)
            with self.assertRaisesRegex(RuntimeError, 'non-finite'):
                state.update(latent, keys)
            with self.assertRaisesRegex(RuntimeError, 'stale'):
                state.finish()
            with self.assertRaisesRegex(RuntimeError, 'stale'):
                state.update(latent[:32], keys[:32])
        finally:
            kernel.close()

    @torch.inference_mode()
    def test_finish_allocates_on_cpu_and_accepts_empty_tiles(self):
        ql, qs, latent, keys = problem(heads=3, rank=8, shared=4, tokens=20)
        kernel = NativeCpuKernel(2, chunk=4)
        try:
            state = kernel.softmax(ql, qs, 1.)
            state.update(latent[:0], keys[:0])
            state.update(latent, keys)
            with torch.device('meta'):
                output, lse = state.finish()
            self.assertEqual((output.device.type, lse.device.type), ('cpu', 'cpu'))
            self.assertTrue(output.isfinite().all())
        finally:
            kernel.close()

    @torch.inference_mode()
    def test_profile_counts_each_phase_without_changing_the_result(self):
        ql, qs, latent, keys = problem()
        kernel = NativeCpuKernel(2, chunk=64)
        try:
            plain = native(kernel, ql, qs, latent, keys, .25)
            kernel.set_profile(True)
            timed = native(kernel, ql, qs, latent, keys, .25)
            profile = kernel.read_profile()
            kernel.set_profile(False)
        finally:
            kernel.close()
        self.assertTrue(torch.equal(plain[0], timed[0]) and torch.equal(plain[1], timed[1]))
        self.assertGreater(profile['windows'], 0)
        self.assertGreater(profile['compute_ms'], 0)
        self.assertEqual(len(profile['busy_ms']), 2)

    def test_probe_rejects_wrong_threads_and_changed_results(self):
        row = dict(name='native-t2-c256', kernel='native', threads=2, chunk=256)
        output, lse = torch.ones(2), torch.zeros(1)
        references = {}
        check_round(row, 1, output, lse, references)
        check_round(dict(row, threads=6), 1, output.clone(), lse.clone(), references)
        with self.assertRaisesRegex(ValueError, 'changed'):
            check_round(row, 1, output + 1, lse, references)
        with self.assertRaisesRegex(ValueError, 'PyTorch threads'):
            check_round(row, 2, output, lse, references)
        with self.assertRaisesRegex(ValueError, 'PyTorch threads'):
            check_round(dict(name='torch-t6', kernel='torch', threads=6, chunk=None), 1, output, lse, {})

    @torch.inference_mode()
    def test_agrees_with_the_torch_softmax(self):
        ql, qs, latent, keys = problem()
        reference = _OnlineSoftmax(ql, qs, .25)
        for piece, shared in zip(latent.split(128), keys.split(128)):
            reference.update(piece, shared)
        expected, expected_lse = reference.finish()
        kernel = NativeCpuKernel(4)
        try:
            output, lse = native(kernel, ql, qs, latent, keys, .25)
        finally:
            kernel.close()
        torch.testing.assert_close(output, expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(lse, expected_lse, atol=5e-5, rtol=2e-5)


class NativeDecodeTests(unittest.TestCase):
    setUp = test_kimi_split.SplitTests.setUp
    fixture = test_kimi_split.SplitTests.fixture

    def bf16_fixture(self):
        module, store, query = self.fixture()
        store.latent = store.latent.bfloat16()
        store.shared = store.shared.bfloat16()
        return module, store, query

    @torch.inference_mode()
    def test_all_schedules_match_absorbed(self):
        module, store, query = self.bf16_fixture()
        worker = SplitCPUWorker(threads=2, native=True)
        try:
            expected = absorbed_decode(module, query, store, key_tile=7).float()
            for arguments in (dict(cpu_share=.25), dict(schedule='two_ended'),
                              dict(schedule='two_ended_paced'),
                              dict(schedule='two_ended', async_merge=True)):
                stats = []
                actual = split_decode(module, query, store, 5, cpu_worker=worker, cpu_key_tile=3,
                                      stats=stats, **arguments)
                torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-3)
                self.assertEqual(stats[0]['cpu_tokens'] + stats[0]['gpu_tokens'], 29)
        finally:
            worker.close()

    @torch.inference_mode()
    def test_two_ended_schedules_match_selected_decode(self):
        module, store, query = self.bf16_fixture()
        selector = MicroBoundSelector(29, block_size=4, micro_size=2, fraction=.3,
                                      sink_blocks=1, recent_blocks=1)
        selector.observe(module, store, store.latent[None, None], store.shared[None, None], 0)
        expected = selector.decode(module, query, store, key_tile=3).float()
        selected = selector.metrics['selected_tokens']
        self.assertLess(selected, 29)
        worker = SplitCPUWorker(threads=2, native=True)
        try:
            for schedule in ('two_ended', 'two_ended_paced'):
                stats = []
                actual = split_decode(module, query, store, 3, selector=selector, cpu_worker=worker,
                                      cpu_key_tile=2, stats=stats, schedule=schedule, async_merge=True)
                torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-3)
                self.assertEqual(stats[0]['cpu_tokens'] + stats[0]['gpu_tokens'], selected)
        finally:
            worker.close()

    def test_workers_keep_their_thread_counts(self):
        before = torch.get_num_threads()
        torch_worker = SplitCPUWorker(threads=3)
        native_worker = SplitCPUWorker(threads=2, native=True)
        try:
            self.assertEqual(torch_worker.submit(torch.get_num_threads).result(), 3)
            self.assertEqual(native_worker.submit(torch.get_num_threads).result(), 1)
        finally:
            torch_worker.close()
            native_worker.close()
            torch.set_num_threads(before)

    @torch.inference_mode()
    def test_torch_worker_is_unchanged(self):
        worker = SplitCPUWorker(threads=1)
        try:
            self.assertIsNone(worker.kernel)
            module, store, query = self.fixture()
            self.assertIsInstance(worker.softmax(*prepare_absorbed_query(module, query), 1.),
                                  _OnlineSoftmax)
        finally:
            worker.close()


if __name__ == '__main__':
    unittest.main()
