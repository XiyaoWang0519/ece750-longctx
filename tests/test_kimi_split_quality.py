import unittest

import torch

from analysis.kimi_split_quality import summarize
from bench.kimi_split_quality import PATHS, greedy, questions


def row(case, path, correct, ids, limit=False):
    return dict(event='quality', case_id=case, path=path, task=case.split('-')[0], answer='1234567',
                correct=correct, strict_answer_only=correct, hit_output_limit=limit,
                generated_ids=ids, generated_tokens=len(ids))


class FakeModel:
    def __init__(self, tokens):
        self.tokens = iter(tokens)
        self.positions = []

    def __call__(self, token, past_key_values, use_cache, logits_to_keep, position_ids, attention_mask):
        self.positions.append(int(position_ids))
        logits = torch.zeros(1, 1, 8)
        logits[0, 0, next(self.tokens)] = 1
        return type('Output', (), dict(logits=logits))()


class QualityTests(unittest.TestCase):
    def test_paths_cover_exact_and_retrieved_decode(self):
        self.assertEqual([case.name for case in PATHS], ['full-gpu', 'full-split', 'fine10-gpu', 'fine10-split'])
        self.assertEqual([case.fraction for case in PATHS], [1., 1., .1, .1])
        self.assertEqual([case.backend for case in PATHS], ['absorbed', 'split', 'selected', 'split'])

    def test_questions_alternate_tasks_and_keep_the_published_seeds(self):
        plan = questions()
        self.assertEqual(len(plan), 24)
        self.assertEqual(plan[:4], [('needle', 12000), ('two_hop', 13000), ('needle', 12001), ('two_hop', 13001)])
        self.assertEqual(len(set(plan)), 24)

    def test_greedy_stops_at_a_stop_token_and_advances_positions(self):
        first = torch.zeros(8)
        first[3] = 1
        model = FakeModel([4, 7])
        generated, stop = greedy(model, None, first, 100, {7}, 10)
        self.assertEqual((generated, stop), ([3, 4], 7))
        self.assertEqual(model.positions, [100, 101])

    def test_greedy_reports_the_output_limit(self):
        first = torch.zeros(8)
        first[3] = 1
        generated, stop = greedy(FakeModel([3, 3, 3]), None, first, 0, {7}, 3)
        self.assertEqual((generated, stop), ([3, 3, 3], None))

    def test_summary_uses_complete_questions_and_lists_disagreements(self):
        paths = ['full-gpu', 'fine10-gpu']
        rows = [dict(event='started', paths=paths, questions=3),
                row('needle-1', 'full-gpu', True, [1, 2]), row('needle-1', 'fine10-gpu', True, [1, 2]),
                row('two_hop-2', 'full-gpu', True, [1, 2]), row('two_hop-2', 'fine10-gpu', False, [1, 3], True),
                row('needle-3', 'full-gpu', True, [1])]
        result = summarize(rows)
        self.assertEqual((result['questions_complete'], result['finished']), (2, False))
        self.assertEqual(result['paths']['full-gpu']['correct'], 2)
        fine = result['paths']['fine10-gpu']
        self.assertEqual((fine['correct'], fine['normal_stops'], fine['same_tokens_as_reference']), (1, 1, 1))
        self.assertEqual(fine['correct_by_task'], dict(needle=1, two_hop=0))
        self.assertEqual([item['case_id'] for item in result['disagreements']], ['two_hop-2'])


if __name__ == '__main__':
    unittest.main()
