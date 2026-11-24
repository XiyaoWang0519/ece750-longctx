import unittest

from accuracy.kimi_long_protocol import SENTINEL, Stage, build_plan, question_suffix
from analysis.kimi_long_quality import summarize_long


class FakeTokenizer:
    """Reversible one-character-per-token tokenizer."""
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return '<u>' + messages[0]['content'] + '</u><a>'

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, ids):
        return ''.join(chr(i) for i in ids)


STAGES = (Stage('short', 20480, 2, 2), Stage('long', 40960, 2, 2))
CORPUS = [ord('a') + i % 26 for i in range(5000)]


def row(case, path, correct, ids, digest='same'):
    return dict(event='quality', case_id=case, path=path, task='needle', answer='1234567', correct=correct,
                strict_answer_only=correct, hit_output_limit=False, generated_ids=ids,
                generated_tokens=len(ids), first_logits_sha256=digest)


class LongQualityTests(unittest.TestCase):
    def setUp(self):
        self.tok = FakeTokenizer()
        self.plan = build_plan(self.tok, CORPUS, 7, STAGES)

    def test_prefix_has_the_final_length_and_is_reproducible(self):
        self.assertEqual(len(self.plan['prefix']), 40960)
        self.assertEqual(self.plan['prefix_sha256'], build_plan(self.tok, CORPUS, 7, STAGES)['prefix_sha256'])

    def test_every_answer_fact_is_inside_its_stage_prefix(self):
        text = self.tok.decode(self.plan['prefix'])
        limits = {stage.name: stage.prefix for stage in STAGES}
        self.assertEqual(len(self.plan['questions']), 8)
        for question in self.plan['questions']:
            visible = text[:limits[question.stage]]
            self.assertEqual(visible.count(question.answer), 1, question.id)
            self.assertLess(max(question.fact_starts), limits[question.stage])
            self.assertEqual(len(question.fact_starts), 1 if question.task == 'needle' else 2)

    def test_two_hop_question_can_be_followed_through_the_text(self):
        text = self.tok.decode(self.plan['prefix'])
        question = next(q for q in self.plan['questions'] if q.task == 'two_hop')
        key = question.text.split('assigned to ')[1].split(',')[0]
        person = text.split(f'The person assigned to {key} is ')[1].split('.')[0]
        self.assertIn(f'The access code assigned to {person} is {question.answer}.', text)

    def test_suffix_ends_with_the_assistant_turn(self):
        suffix = question_suffix(self.tok, self.plan['questions'][0], self.plan['tail'])
        self.assertTrue(self.tok.decode(suffix).endswith('</u><a>'))
        self.assertNotIn(SENTINEL, self.tok.decode(suffix))

    def test_summary_counts_losses_and_start_state(self):
        paths = ['full-gpu', 'fine10-gpu']
        rows = [dict(event='started', paths=paths, questions=2),
                row('a', 'full-gpu', True, [1]), row('a', 'fine10-gpu', False, [2]),
                row('b', 'full-gpu', False, [3]), row('b', 'fine10-gpu', True, [4], 'different')]
        result = summarize_long(rows)
        self.assertEqual(result['paired_with_reference']['fine10-gpu'], dict(lost=1, gained=1))
        self.assertEqual(result['same_start_state'], 1)


if __name__ == '__main__':
    unittest.main()
