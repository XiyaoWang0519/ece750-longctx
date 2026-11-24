"""One long passage with many planted facts, so questions can share a single prefill.

Each stage is a prefix length with its own questions. Facts for a stage are spread
evenly over that prefix. Facts for the other stage stay in the text as distractors.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import random

SENTINEL = '@@PASSAGE_AND_QUESTION@@'
INSTRUCTION = 'Read the following text and answer the final question.\n'
LETTERS = 'ABCDEFGHJKLMNPQRSTUVWXYZ'


@dataclass(frozen=True)
class Stage:
    name: str
    prefix: int
    questions_per_task: int
    distractors_per_task: int


@dataclass(frozen=True)
class Question:
    id: str
    stage: str
    task: str
    answer: str
    text: str
    fact_starts: tuple


STAGE_512K = Stage('512k', 523264, 12, 12)
STAGE_1M = Stage('1m', 1047552, 12, 12)
STAGE_SMOKE = Stage('smoke', 7168, 1, 1)


def chat_parts(tok):
    rendered = tok.apply_chat_template([{'role': 'user', 'content': SENTINEL}], tokenize=False,
                                       add_generation_prompt=True)
    if rendered.count(SENTINEL) != 1:
        raise ValueError('Chat template must contain the content exactly once')
    return rendered.split(SENTINEL)


def _names(rng, prefix, count, used):
    result = []
    while len(result) < count:
        name = prefix + ''.join(rng.choices(LETTERS, k=7))
        if name not in used:
            used.add(name)
            result.append(name)
    return result


def _stage_facts(rng, stage, codes, used):
    count = stage.questions_per_task + stage.distractors_per_task
    facts, questions = [], []
    keys = _names(rng, 'KEY_', count, used)
    for index, key in enumerate(keys):
        code = str(next(codes))
        ident = f'{stage.name}-needle-{index}' if index < stage.questions_per_task else None
        facts.append((f'\nThe access code for {key} is {code}.\n', ident))
        if ident:
            questions.append((ident, 'needle', code,
                              f'What is the access code for {key}? Output only its seven digits.'))
    keys = _names(rng, 'KEY_', count, used)
    people = _names(rng, 'PERSON_', count, used)
    for index, (key, person) in enumerate(zip(keys, people)):
        code = str(next(codes))
        ident = f'{stage.name}-two_hop-{index}' if index < stage.questions_per_task else None
        facts.append((f'\nThe person assigned to {key} is {person}.\n', ident))
        facts.append((f'\nThe access code assigned to {person} is {code}.\n', ident))
        if ident:
            questions.append((ident, 'two_hop', code,
                              f'Find the person assigned to {key}, then their access code. '
                              'Output only its seven digits.'))
    rng.shuffle(facts)
    return facts, questions


def build_plan(tok, corpus, seed, stages):
    """Return the shared prefix tokens, the chat suffix tokens and the questions."""
    stages = sorted(stages, key=lambda stage: stage.prefix)
    rng = random.Random(seed)
    head_text, tail_text = chat_parts(tok)
    header = tok.encode(head_text + INSTRUCTION, add_special_tokens=False)
    tail = tok.encode(tail_text, add_special_tokens=False)
    total = sum(2 * (s.questions_per_task + s.distractors_per_task) + s.questions_per_task
                + s.distractors_per_task for s in stages)
    codes = iter(rng.sample(range(1_000_000, 10_000_000), total))
    used, placements, pending = set(), [], []
    for stage in stages:
        facts, questions = _stage_facts(rng, stage, codes, used)
        margin = min(8192, stage.prefix // 8)
        low, high = len(header) + 64, stage.prefix - margin
        width = (high - low) / len(facts)
        for index, (text, ident) in enumerate(facts):
            where = low + int(width * index) + rng.randrange(max(1, int(width)))
            placements.append((where, tok.encode(text, add_special_tokens=False), ident))
        pending.extend((stage, *question) for question in questions)
    placements.sort(key=lambda item: item[0])

    final = stages[-1].prefix
    offset = rng.randrange(len(corpus))
    rotated = corpus[offset:] + corpus[:offset]
    hay = (rotated * (final // len(rotated) + 1))[:final]
    out, previous, starts = list(header), 0, {}
    for where, tokens, ident in placements:
        hay_position = max(previous, where - len(header))
        out.extend(hay[previous:hay_position])
        previous = hay_position
        if ident:
            starts.setdefault(ident, []).append(len(out))
        out.extend(tokens)
    out.extend(hay[previous:previous + final - len(out)])
    if len(out) != final:
        raise ValueError('Passage does not fill the final prefix')

    questions = []
    for stage, ident, task, answer, text in pending:
        fact_starts = tuple(starts[ident])
        if max(fact_starts) + 64 > stage.prefix:
            raise ValueError(f'{ident} has a fact beyond its prefix')
        questions.append(Question(ident, stage.name, task, answer, text, fact_starts))
    order = {'needle': 0, 'two_hop': 1}
    questions.sort(key=lambda q: (q.stage, int(q.id.rsplit('-', 1)[1]), order[q.task]))
    return dict(prefix=out, tail=tail, questions=questions, corpus_offset=offset,
                prefix_sha256=hashlib.sha256(json.dumps(out, separators=(',', ':')).encode()).hexdigest())


def question_suffix(tok, question, tail):
    return tok.encode('\n' + question.text, add_special_tokens=False) + tail


def question_record(question, prefix):
    return {**asdict(question), 'depths': [start / prefix for start in question.fact_starts]}
