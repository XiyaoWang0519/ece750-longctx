"""Fixed diagnostic interventions on the original failed 1M example."""
import re

KEY = 'KEY_FDLAURA'
PERSON = 'PERSON_SBASFXY'
CODE = '9203083'
COMMON_SHA = '14e21e0756a343eff8b722d4de6bbdd789d468d5175d2cc468d60e4742da11e6'
ANCHOR_SHA = '283ea043825f8314de3b464fa45ef9f6896e233ced275245b31f4a83a7990f55'
QUESTIONS = [
    ('anchor_before', f'Find the person assigned to {KEY}, then their access code. Output only its seven digits.', CODE, 'code'),
    ('person', f'Who is the person assigned to {KEY}? Output only the person\'s identifier.', PERSON, 'person'),
    ('code', f'What is the access code assigned to {PERSON}? Output only its seven digits.', CODE, 'code'),
    ('anchor_after', f'Find the person assigned to {KEY}, then their access code. Output only its seven digits.', CODE, 'code'),
]


def score(prediction, answer, answer_type):
    pattern = r'(?<!\d)\d{7}(?!\d)' if answer_type == 'code' else r'(?<![A-Za-z0-9_])PERSON_[A-Z]{7}(?![A-Za-z0-9_])'
    values = sorted(set(re.findall(pattern, prediction)))
    return {'correct': values == [answer], 'strict_answer_only': prediction.strip() == answer,
            'distinct_answers': values}


def diagnose(full_rows, original_ids):
    """Conditional evidence, not a general causal/benchmark claim."""
    before, after = full_rows['anchor_before'], full_rows['anchor_after']
    if any(r['hit_output_limit'] for r in full_rows.values()):
        return 'inconclusive_output_limit'
    if before['generated_ids'] != after['generated_ids'] or before['stop_id'] != after['stop_id']:
        return 'inconclusive_anchor_changed_within_run'
    if before['generated_ids'] != original_ids or before['stop_id'] != 163586:
        return 'inconclusive_original_failure_not_exactly_reproduced'
    if not full_rows['code']['correct']:
        return 'direct_code_retrieval_failed_even_with_person_provided'
    if not full_rows['person']['correct']:
        return 'direct_person_retrieval_failed_but_direct_code_succeeded'
    return 'both_single_hops_succeed_but_original_two_hop_fails'
