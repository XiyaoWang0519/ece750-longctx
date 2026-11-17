from pathlib import Path
import runpy
import unittest

from accuracy.kimi_singlehop_protocol import score, diagnose


class ProtocolTests(unittest.TestCase):
    def test_scoring_rejects_ambiguous_or_partial_answers(self):
        self.assertTrue(score('Answer: **PERSON_SBASFXY**.', 'PERSON_SBASFXY', 'person')['correct'])
        for text in ('PERSON_SBASFXYZ', 'XPERSON_SBASFXY', 'PERSON_SBASFXY PERSON_EKJUUYR', '9203083'):
            self.assertFalse(score(text, 'PERSON_SBASFXY', 'person')['correct'])
        self.assertTrue(score('Code: 9203083', '9203083', 'code')['correct'])
        self.assertFalse(score('9203083 or 1920980', '9203083', 'code')['correct'])

    def test_diagnosis_requires_reproducible_anchor_and_uncapped_outputs(self):
        rows = {name: {'correct': name in ('person', 'code'), 'generated_ids': [1, 2],
                       'stop_id': 163586, 'hit_output_limit': False}
                for name in ('anchor_before', 'person', 'code', 'anchor_after')}
        self.assertEqual(diagnose(rows, [1, 2]), 'both_single_hops_succeed_but_original_two_hop_fails')
        rows['code']['correct'] = False
        self.assertEqual(diagnose(rows, [1, 2]), 'direct_code_retrieval_failed_even_with_person_provided')
        rows['code']['hit_output_limit'] = True
        self.assertEqual(diagnose(rows, [1, 2]), 'inconclusive_output_limit')
        rows['code']['hit_output_limit'] = False
        rows['anchor_after']['generated_ids'] = [3]
        self.assertEqual(diagnose(rows, [1, 2]), 'inconclusive_anchor_changed_within_run')
        rows['anchor_before']['generated_ids'] = [3]
        self.assertEqual(diagnose(rows, [1, 2]), 'inconclusive_original_failure_not_exactly_reproduced')


class BranchTests(unittest.TestCase):
    def test_real_tiny_model_repeated_anchor_survives_other_suffix_and_policy(self):
        import torch
        from transformers.cache_utils import DynamicCache
        from test_kimi_capacity import CapacityTests
        PrefixBranches = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'bench/kimi_1m_singlehop_diagnostic.py'))['PrefixBranches']
        from bench.kimi_microbound_1m import cache_to
        from kvoffload.kimi_capacity import KimiCapacityOffload
        from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
        fixture = CapacityTests()
        fixture.setUp()
        model = fixture.model
        selector = CapacityMicroBoundSelector(64, block_size=4, micro_size=2, fraction=.5,
                                             sink_blocks=1, recent_blocks=1)
        adapter = KimiCapacityOffload(model, 64, query_tile=4, key_tile=8,
                                    decode_backend='absorbed', decode_key_tile=8, selector=selector)
        def forward(ids, cache, start):
            return model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1,
                         position_ids=torch.arange(start, start + ids.shape[1])[None],
                         attention_mask={'full_attention': None, 'linear_attention': None}).logits
        def prefill(ids, cache, start, tag):
            for a in range(0, ids.shape[1], 4):
                logits = forward(ids[:, a:a+4], cache, start+a)
            return logits
        try:
            with torch.inference_mode():
                cache = DynamicCache(config=model.config)
                prefill(fixture.ids[:, :16], cache, 0, 'common')
                branches = PrefixBranches(model, adapter, selector, cache_to(cache, 'cpu'), 16, 'cpu', cache_to, prefill)
                runs = []
                for suffix in ([4, 5, 6], [40, 41], [4, 5, 6]):
                    saved, first, n = branches.branch(suffix, 'test')
                    outputs = {}
                    for policy in ('full', 'fine10'):
                        cc = branches.restore(saved, n, policy)
                        outputs[policy] = [first.clone()]
                        for i, token in enumerate([20, 21, 22]):
                            outputs[policy].append(forward(torch.tensor([[token]]), cc, n+i).clone())
                    runs.append(outputs)
                for policy in ('full', 'fine10'):
                    for before, after in zip(runs[0][policy], runs[2][policy]):
                        torch.testing.assert_close(before, after, atol=0, rtol=0)
        finally:
            adapter.close()


if __name__ == '__main__':
    unittest.main()
