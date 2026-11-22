import copy
import os
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache

from bench.kimi_expanded_measure import validate_config
from kvoffload import kimi_latent
from kvoffload.kimi_capacity import CpuLatents, KimiCapacityOffload
from kvoffload.kimi_latent import absorbed_decode, iter_gpu_claims
from kvoffload.kimi_microbound import MicroBoundSelector
from kvoffload.kimi_prefetch import FullHistoryPrefetch
from kvoffload.kimi_split import SplitCPUWorker, TwoEndedClaims, resolve_balance, split_decode
from tests.test_kimi_split import SplitTests


def tokens(spans):
    return [position for begin, end in spans for position in range(begin, end)]


class ClaimTests(unittest.TestCase):
    def test_ends_meet_across_fragmented_runs(self):
        claims = TwoEndedClaims([(2, 5), (8, 8), (10, 14)])
        self.assertEqual(claims.claim_front(2), [(2, 4)])
        self.assertEqual(claims.claim_back(3), [(11, 14)])
        self.assertEqual(claims.claim_front(1), [(4, 5)])
        self.assertEqual(claims.claim_back(9), [(10, 11)])
        self.assertIsNone(claims.claim_front(1))
        self.assertIsNone(claims.claim_back(1))

    def test_claim_can_cross_a_gap(self):
        claims = TwoEndedClaims([(0, 2), (5, 7)])
        self.assertEqual(claims.claim_front(3), [(0, 2), (5, 6)])
        self.assertEqual(claims.claim_back(3), [(6, 7)])

    def test_stop_ends_both_sides(self):
        claims = TwoEndedClaims([(0, 10)])
        claims.stop()
        self.assertIsNone(claims.claim_front(1))
        self.assertIsNone(claims.claim_back(1))

    def test_concurrent_claims_cover_every_token_once(self):
        runs = [(0, 700), (900, 1500), (1600, 2400)]
        claims = TwoEndedClaims(runs)
        seen = [[], []]

        def consume(claim, size, out):
            while (spans := claim(size)) is not None:
                out.extend(tokens(spans))

        threads = [threading.Thread(target=consume, args=(claims.claim_front, 3, seen[0])),
                   threading.Thread(target=consume, args=(claims.claim_back, 7, seen[1]))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(seen[0] + seen[1]), tokens(runs))


class FakeEvent:
    def __init__(self, log, names):
        self.name = names.pop(0)
        self.log = log

    def record(self, stream=None):
        self.log.append(('record', self.name))

    def synchronize(self):
        self.log.append(('synchronize', self.name))


class FakeStream:
    def wait_stream(self, stream):
        pass

    def wait_event(self, event):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ClaimStreamTests(unittest.TestCase):
    def stream(self, batches):
        """Drive the CUDA branch with CPU tensors and fake stream primitives."""
        store = SimpleNamespace(latent=torch.arange(40.).view(20, 2), shared=torch.arange(60.).view(20, 3))
        log = []
        names = ['ready0', 'ready1', 'consumed0', 'consumed1']
        pending = list(batches)

        def claim():
            log.append(('claim',))
            return pending.pop(0) if pending else None

        real_empty = torch.empty

        def empty(shape, dtype, device=None, pin_memory=False):
            return real_empty(shape, dtype=dtype)

        with patch.object(kimi_latent, '_cuda_copy_stream', return_value=FakeStream()), \
             patch.dict(kimi_latent._PINNED_STAGE_CACHE, clear=True), \
             patch('torch.cuda.current_stream', return_value=FakeStream()), \
             patch('torch.cuda.stream', side_effect=lambda stream: stream), \
             patch('torch.cuda.Event', side_effect=lambda: FakeEvent(log, names)), \
             patch('torch.empty', side_effect=empty), \
             patch.object(torch.Tensor, 'record_stream', lambda self, stream: None, create=True):
            output = [(l.clone(), s.clone()) for l, s in
                      iter_gpu_claims(store, claim, 4, SimpleNamespace(type='cuda'))]
        return store, output, log

    def test_next_claim_waits_for_the_tile_before_the_running_one(self):
        _, _, log = self.stream([[(16, 20)], [(12, 16)], [(8, 12)]])
        self.assertEqual(log.count(('claim',)), 4)
        second_claim = [i for i, row in enumerate(log) if row == ('claim',)][1]
        self.assertNotIn(('synchronize', 'consumed0'), log[:second_claim])
        third_claim = [i for i, row in enumerate(log) if row == ('claim',)][2]
        self.assertIn(('synchronize', 'consumed0'), log[:third_claim])
        self.assertIn(('record', 'consumed1'), log[:third_claim])

    def test_streams_contiguous_and_fragmented_claims_exactly(self):
        batches = [[(16, 20)], [(1, 3), (6, 8)], [(10, 11)]]
        store, output, _ = self.stream(batches)
        for batch, (latent, shared) in zip(batches, output):
            index = tokens(batch)
            torch.testing.assert_close(latent, store.latent[index], atol=0, rtol=0)
            torch.testing.assert_close(shared, store.shared[index], atol=0, rtol=0)

    def test_empty_claim_yields_nothing(self):
        _, output, log = self.stream([])
        self.assertEqual(output, [])
        self.assertEqual(log, [('claim',)])


class TwoEndedDecodeTests(unittest.TestCase):
    setUp = SplitTests.setUp
    fixture = SplitTests.fixture

    @torch.inference_mode()
    def test_matches_absorbed_for_full_selected_and_explicit_positions(self):
        module, store, query = self.fixture()
        worker = SplitCPUWorker(threads=1)
        try:
            expected = absorbed_decode(module, query, store, key_tile=7)
            for key_tile, cpu_tile in ((5, 3), (32768, 1), (1, 29)):
                stats = []
                actual = split_decode(module, query, store, key_tile, cpu_worker=worker,
                                      cpu_key_tile=cpu_tile, schedule='two_ended', stats=stats)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
                row = stats[0]
                self.assertEqual(row['cpu_tokens'] + row['gpu_tokens'], 29)
                self.assertAlmostEqual(row['balance_share'], row['cpu_tokens'] / 29)
                self.assertEqual(row['schedule'], 'two_ended')
            selector = MicroBoundSelector(29, block_size=4, micro_size=2, fraction=.1,
                                          sink_blocks=1, recent_blocks=1)
            selector.observe(module, store, store.latent[None, None], store.shared[None, None], 0)
            torch.testing.assert_close(
                split_decode(module, query, store, 3, selector=selector, cpu_worker=worker,
                             schedule='two_ended'),
                selector.decode(module, query, store, key_tile=3), atol=2e-6, rtol=3e-5)
            positions = torch.tensor([0, 1, 6, 8, 9, 28])
            torch.testing.assert_close(
                split_decode(module, query, store, 2, selected_positions=positions,
                             cpu_worker=worker, schedule='two_ended'),
                split_decode(module, query, store, 2, selected_positions=positions),
                atol=2e-6, rtol=3e-5)
        finally:
            worker.close()

    @torch.inference_mode()
    def test_faster_side_takes_the_remaining_work(self):
        module, store, query = self.fixture()
        expected = absorbed_decode(module, query, store, key_tile=7)
        real = kimi_latent.iter_gpu_claims
        worker = SplitCPUWorker(threads=1)

        def stalled_gpu(storage, claim, max_tile, device):
            while claims_left():
                threading.Event().wait(.001)
            yield from real(storage, claim, max_tile, device)

        created = []

        class Recorder(TwoEndedClaims):
            def __init__(self, runs):
                super().__init__(runs)
                created.append(self)

        def claims_left():
            return not created or created[-1].front < created[-1].back

        try:
            stats = []
            with patch('kvoffload.kimi_split.TwoEndedClaims', Recorder), \
                 patch('kvoffload.kimi_split.iter_gpu_claims', stalled_gpu):
                actual = split_decode(module, query, store, 5, cpu_worker=worker, cpu_key_tile=2,
                                      schedule='two_ended', stats=stats)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
            self.assertEqual((stats[0]['cpu_tokens'], stats[0]['gpu_tokens']), (29, 0))

            release = threading.Event()
            blocked = worker.submit(release.wait)
            stats.clear()
            done = threading.Timer(.05, release.set)
            done.start()
            actual = split_decode(module, query, store, 5, cpu_worker=worker, cpu_key_tile=2,
                                  schedule='two_ended', stats=stats)
            done.join()
            blocked.result()
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)
            self.assertEqual((stats[0]['cpu_tokens'], stats[0]['gpu_tokens']), (0, 29))
        finally:
            release_all = locals().get('release')
            if release_all is not None:
                release_all.set()
            worker.close()

    @torch.inference_mode()
    def test_gpu_failure_stops_cpu_claims_and_reraises(self):
        module, store, query = self.fixture()
        worker = SplitCPUWorker(threads=1)

        def failing(*args):
            raise RuntimeError('gpu failed')
            yield

        try:
            with patch('kvoffload.kimi_split.iter_gpu_claims', failing), \
                 self.assertRaisesRegex(RuntimeError, 'gpu failed'):
                split_decode(module, query, store, 5, cpu_worker=worker, schedule='two_ended')
            self.assertTrue(worker.submit(lambda: True).result())
        finally:
            worker.close()

    @torch.inference_mode()
    def test_invalid_two_ended_requests(self):
        module, store, query = self.fixture()
        worker = SplitCPUWorker(threads=1)
        try:
            with self.assertRaises(ValueError):
                split_decode(module, query, store, schedule='two_ended')
            with self.assertRaises(ValueError):
                split_decode(module, query, store, cpu_share=.25, cpu_worker=worker,
                             schedule='two_ended')
            with self.assertRaises(ValueError):
                split_decode(module, query, store, cpu_worker=worker, schedule='unknown')
        finally:
            worker.close()

    @torch.inference_mode()
    def test_whole_model_decode_matches_absorbed(self):
        ids = torch.randint(3, self.model.config.vocab_size, (1, 31))
        adapter = KimiCapacityOffload(self.model, 31, query_tile=5, key_tile=7, decode_key_tile=3)
        try:
            cache = DynamicCache(config=self.model.config)
            self.model(ids[:, :28], past_key_values=cache, use_cache=True,
                       position_ids=torch.arange(28)[None],
                       attention_mask={'full_attention': None, 'linear_attention': None})
            saved = copy.deepcopy(cache)
            outputs = []
            for backend, execution, schedule in (('absorbed', 'serial', 'fixed'),
                                                 ('split', 'concurrent', 'two_ended')):
                adapter.decode_backend, adapter.split_execution = backend, execution
                adapter.split_schedule = schedule
                cache = copy.deepcopy(saved)
                for store in adapter.stores.values():
                    store.length = 28
                logits = [self.model(ids[:, i:i+1], past_key_values=cache, use_cache=True,
                                     position_ids=torch.tensor([[i]]),
                                     attention_mask={'full_attention': None, 'linear_attention': None}).logits
                          for i in range(28, 31)]
                outputs.append(torch.cat(logits, dim=1))
            torch.testing.assert_close(outputs[1], outputs[0], atol=2e-5, rtol=2e-4)
            self.assertEqual(len(adapter.split_stats), 3)
            self.assertTrue(all(row['schedule'] == 'two_ended' for row in adapter.split_stats))
            adapter.split_schedule = 'two_ended'
            with self.assertRaises(ValueError):
                FullHistoryPrefetch(adapter)
        finally:
            adapter.close()

    def test_measurement_config_rules(self):
        config = dict(name='probe', backend='split', fraction=1., share=0., execution='concurrent',
                      prefetch=False, key_tile=32768, cpu_key_tile=1024, schedule='two_ended')
        validate_config(config, 6)
        for change in ({'share': .25}, {'execution': 'serial'}, {'prefetch': True},
                       {'backend': 'absorbed'}, {'schedule': 'unknown'}):
            with self.assertRaises(ValueError):
                validate_config(dict(config, **change), 6)

    @unittest.skipUnless(os.environ.get('KIMI_TEST_CUDA') == '1', 'GPU allocation required')
    @torch.inference_mode()
    def test_cuda_two_ended_matches_oracle(self):
        module, store, query = self.fixture()
        pinned = CpuLatents(29, module.kv_lora_rank, module.qk_rope_head_dim,
                            torch.float32, pin_memory=True)
        pinned.append(store.latent[None, None], store.shared[None, None])
        module_gpu = copy.deepcopy(module).cuda()
        query_gpu = query.cuda()
        expected = absorbed_decode(module, query, store, key_tile=5)
        worker = SplitCPUWorker(threads=1)
        try:
            for tile in (3, 7, 32):
                for cpu_tile in (1, 4):
                    stats = []
                    actual = split_decode(module_gpu, query_gpu, pinned, tile, cpu_worker=worker,
                                          cpu_key_tile=cpu_tile, schedule='two_ended', stats=stats).cpu()
                    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
                    self.assertEqual(stats[0]['cpu_tokens'] + stats[0]['gpu_tokens'], 29)
                    row = resolve_balance(stats[0])
                    self.assertNotIn('gpu_timing', row)
                    self.assertGreaterEqual(row['gpu_partition_ms'], 0)
            positions = torch.tensor([0, 1, 6, 8, 9, 13, 14, 15, 22, 28])
            reference = split_decode(module, query, store, 3, selected_positions=positions)
            actual = split_decode(module_gpu, query_gpu, pinned, 3, selected_positions=positions,
                                  cpu_worker=worker, schedule='two_ended').cpu()
            torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-4)
        finally:
            worker.close()


if __name__ == '__main__':
    unittest.main()
