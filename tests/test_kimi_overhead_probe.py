import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache

from analysis.kimi_overhead_probe import summarize, timeline
from bench.kimi_capacity_probe import tiny_model
from bench.kimi_overhead_probe import (CASES, COPIERS, OPTIMIZED_CASES, Profile, RETRIEVAL_CASES,
                                       STAGE_CASES, trajectory)
from kvoffload import kimi_latent
from kvoffload.kimi_capacity import KimiCapacityOffload, install_reference_kda
from kvoffload.kimi_microbound import MicroBoundSelector


class FakeEvent:
    clock = 0.

    def __init__(self, enable_timing=False):
        self.time = 0.

    def record(self, stream=None):
        FakeEvent.clock += 1.
        self.time = FakeEvent.clock

    def elapsed_time(self, other):
        return other.time - self.time


class ProbeTrajectoryTests(unittest.TestCase):
    @torch.inference_mode()
    def test_every_case_runs_and_profile_rounds_keep_logits_close(self):
        torch.set_num_threads(1)
        torch.manual_seed(211)
        install_reference_kda()
        model = tiny_model()
        ids = torch.randint(3, model.config.vocab_size, (1, 31))
        adapter = KimiCapacityOffload(model, 31, query_tile=5, key_tile=7)
        try:
            cache = DynamicCache(config=model.config)
            model(ids[:, :28], past_key_values=cache, use_cache=True,
                  position_ids=torch.arange(28)[None],
                  attention_mask={'full_attention': None, 'linear_attention': None})
            saved = copy.deepcopy(cache)

            def restore():
                adapter.split_stats.clear()
                for store in adapter.stores.values():
                    store.length = 28
                return copy.deepcopy(saved)

            with patch('torch.cuda.synchronize') as synchronize, patch('torch.cuda.Event', FakeEvent):
                reference = None
                for case in CASES:
                    profile = Profile()
                    logits, measured = trajectory(model, adapter, restore, ids, 28, case, 3, profile)
                    reference = logits if reference is None else reference
                    torch.testing.assert_close(logits, reference, atol=2e-5, rtol=2e-4)
                    self.assertEqual(len(measured['samples']), 3)
                    self.assertEqual(len(profile.layers), 2*3*len(adapter.originals))
                    self.assertEqual(profile.pending, [])
                    if case.schedule == 'two_ended':
                        self.assertEqual(len(measured['balance']), 3*len(adapter.originals))
                    else:
                        self.assertIsNone(measured['balance'])
                    self.assertIsNone(adapter.split_observer)
                    self.assertEqual(adapter.split_schedule, 'fixed')
                synchronize.reset_mock()
                baseline = next(c for c in CASES if c.name == 'gpu-only')
                forced = next(c for c in CASES if c.sync_after_mla)
                trajectory(model, adapter, restore, ids, 28, baseline, 3)
                plain = synchronize.call_count
                synchronize.reset_mock()
                trajectory(model, adapter, restore, ids, 28, forced, 3)
                self.assertEqual(synchronize.call_count, plain + 3*len(adapter.originals))
        finally:
            adapter.close()


class RetrievalTrajectoryTests(unittest.TestCase):
    @torch.inference_mode()
    def test_retrieval_cases_run_on_the_real_selector(self):
        torch.set_num_threads(1)
        torch.manual_seed(223)
        install_reference_kda()
        model = tiny_model()
        ids = torch.randint(3, model.config.vocab_size, (1, 83))
        selector = MicroBoundSelector(83, block_size=4, micro_size=2, fraction=1.,
                                      sink_blocks=1, recent_blocks=1)
        adapter = KimiCapacityOffload(model, 83, query_tile=5, key_tile=7, selector=selector,
                                      decode_backend='split')
        try:
            cache = DynamicCache(config=model.config)
            model(ids[:, :80], past_key_values=cache, use_cache=True, position_ids=torch.arange(80)[None],
                  attention_mask={'full_attention': None, 'linear_attention': None})
            saved, indexed = copy.deepcopy(cache), selector.snapshot()

            def restore():
                adapter.split_stats.clear()
                selector.restore(indexed)
                for store in adapter.stores.values():
                    store.length = 80
                return copy.deepcopy(saved)

            results = {}
            for case in RETRIEVAL_CASES:
                # This tiny model is FP32 and the test machine lacks the server's CPU numbering,
                # so it uses the PyTorch kernel on an unpinned team.
                unpinned = replace(case, cpu_kernel='torch', cpu_threads=None, cpu_chunk=None,
                                   gpu_tile=case.gpu_tile and 8, cpu_tile=case.cpu_tile and 4)
                with patch('torch.cuda.synchronize'):
                    results[case.name] = trajectory(model, adapter, restore, ids, 80, unpinned, 3)
                self.assertEqual(selector.fraction, 1.)
            for name, (logits, measured) in results.items():
                if name.startswith('fine10'):
                    self.assertLess(measured['selected_tokens'], 3*len(adapter.originals)*81)
                    if '-gpu' in name:  # Split decode counts only CUDA transfers.
                        self.assertGreater(measured['kv_h2d_bytes'], 0)
                    torch.testing.assert_close(logits, results['fine10-gpu'][0], atol=2e-4, rtol=2e-3)
                else:
                    self.assertNotIn('selected_tokens', measured)
                    torch.testing.assert_close(logits, results['gpu-only'][0], atol=2e-4, rtol=2e-3)
            # Stage rounds: the staged gather and the streamed runs are both GPU-only fine10.
            stages = {}
            for case in STAGE_CASES:
                unpinned = replace(case, cpu_kernel='torch', cpu_threads=None, cpu_chunk=None, host_cpus=None,
                                   gpu_tile=case.gpu_tile and 8, cpu_tile=case.cpu_tile and 4)
                for synced in (False, True):
                    profile = Profile()
                    with patch('torch.cuda.synchronize') as synchronize, patch('torch.cuda.Event', FakeEvent):
                        logits, _ = trajectory(model, adapter, restore, ids, 80, unpinned, 3, profile, synced)
                    stages[case.name, synced] = [stage['name'] for stage in profile.stages]
                    reference = results['fine10-gpu' if case.fraction < 1 else 'gpu-only'][0]
                    torch.testing.assert_close(logits, reference, atol=2e-4, rtol=2e-3)
                    # Selection is always serial. The concurrent split's own stages stay unsynchronized.
                    bounded = [name for name in stages[case.name, synced]
                               if case.schedule == 'fixed' or name.startswith('select')]
                    if not synced:
                        plain = synchronize.call_count
                    self.assertEqual(synchronize.call_count, plain + 2*len(bounded)*synced)
                self.assertIsNone(selector.observer)
                self.assertIsNone(adapter.decode_observer)
            # Optimized cases: a native copy team and batched CPU claims leave the logits alone.
            for case in OPTIMIZED_CASES:
                unpinned = replace(case, cpu_kernel='torch', cpu_threads=None, cpu_chunk=None, host_cpus=None,
                                   gpu_tile=case.gpu_tile and 8, cpu_tile=case.cpu_tile and 4)
                with patch('torch.cuda.synchronize'):
                    logits, _ = trajectory(model, adapter, restore, ids, 80, unpinned, 3)
                reference = results['fine10-gpu' if case.fraction < 1 else 'gpu-only'][0]
                torch.testing.assert_close(logits, reference, atol=2e-4, rtol=2e-3)
                self.assertIsNone(kimi_latent._COPIER)
                self.assertFalse(adapter.split_batch_spans)
            self.assertEqual(sorted(COPIERS), [2, 4, 6])
            while COPIERS:
                COPIERS.popitem()[1].close()
            layers = 3*len(adapter.originals)
            for synced in (False, True):
                self.assertEqual(stages['gpu-only', synced], ['attention']*layers)
                self.assertEqual(stages['fine10-gpu-h4', synced],
                                 ['select_score', 'select_d2h', 'gather', 'attention']*layers)
                self.assertEqual(stages['fine10-runs-gpu-h4', synced],
                                 ['select_score', 'select_d2h', 'query_absorption', 'gpu_partition',
                                  'value_projection']*layers)
        finally:
            adapter.close()


class ProbeSummaryTests(unittest.TestCase):
    def rows(self):
        cases = [dict(name='gpu-only', share=0., schedule='fixed'),
                 dict(name='gpu-only-sync-after-mla', share=0., schedule='fixed')]
        shares = (1/128, 1/64, 1/32, 1/16, 3/32, 1/8, 1/4)
        cases += [dict(name=f'fixed-{s:g}', share=s, schedule='fixed') for s in shares]
        cases.append(dict(name='two-ended-c1024', share=0., schedule='two_ended'))
        rows = [dict(event='started', cases=cases)]
        times = {'gpu-only': 1800., 'gpu-only-sync-after-mla': 1800. + 3*112, 'two-ended-c1024': 1700.}
        times.update({f'fixed-{s:g}': 400 + max(1500*(1-s), 12000*s) for s in shares})
        for repeat in range(6):
            for name, value in times.items():
                rows.append(dict(event='measurement', repeat=repeat, case=name, total_ms=value))
        rows.append(dict(event='numerical_comparison', candidate='two-ended-c1024', bit_equal=False,
                         relative_l2=.01, argmax_matches=16))
        rows.append(dict(event='complete'))
        return rows

    def test_reports_hidden_work_penalty_and_balance(self):
        result = summarize(self.rows())
        self.assertAlmostEqual(result['hidden_host_work_ms_per_layer'], 3)
        curve = result['share_curve']
        self.assertAlmostEqual(curve['balance_share_pct'], 100*1500/13500, places=6)
        self.assertAlmostEqual(curve['fixed_penalty_ms_per_layer'], (400 + 1500 - 1800)/112, places=6)
        self.assertEqual(result['cases']['two-ended-c1024']['faster_rounds'], 6)
        self.assertEqual(result['numerics']['two-ended-c1024']['argmax_matches'], 16)

    def test_rejects_missing_repeat(self):
        rows = self.rows()
        rows.remove(next(r for r in rows if r.get('case') == 'gpu-only' and r['repeat'] == 5))
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_timeline_separates_host_lead_and_between_layer_time(self):
        marks = [(0, 3, 'entry', 1, 2), (0, 3, 'exit', 2, 12), (0, 7, 'entry', 6, 14), (0, 7, 'exit', 7, 24)]
        result = timeline(dict(layers=[dict(step=s, layer=l, point=p, host_ms=h, gpu_ms=g)
                                       for s, l, p, h, g in marks]))
        self.assertEqual(result['mla_host'], [1, 1])
        self.assertEqual(result['mla_gpu'], [10, 10])
        self.assertEqual(result['host_lead'], [10, 17])
        self.assertEqual(result['between_host'], [4])
        self.assertEqual(result['between_gpu'], [2])


if __name__ == '__main__':
    unittest.main()
