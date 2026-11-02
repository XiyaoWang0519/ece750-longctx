#!/usr/bin/env python3
"""Offline output audit; does not infer unlogged block coverage or run a model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def analyze(run):
    raw = (run / 'events.jsonl').read_bytes()
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    quality = [e for e in events if e['event'] == 'quality']
    pairs = {(e['context_budget'], e['task'], e['sample'], e['policy']): e for e in quality}
    cases = []
    for q in quality:
        if q['policy'] == 'full' or (q['correct'] and not q['hit_output_limit']):
            continue
        full = pairs[q['context_budget'], q['task'], q['sample'], 'full']
        codes = sorted(set(re.findall(r'(?<!\d)\d{7}(?!\d)', q['prediction'])))
        assert q['correct'] == (codes == [q['answer']])
        target_present = q['answer'] in codes
        if not target_present:
            category = 'target_absent_second_hop_reported_missing_and_capped'
            evidence = 'Output identifies the correct person but claims their code is not provided; lists other codes.'
        elif q['hit_output_limit'] and not q['correct']:
            category = 'target_present_multiple_codes_and_capped'
            evidence = 'Correct person and target code appear, together with distractor codes; no normal stop.'
        elif not q['correct']:
            category = 'target_present_multiple_codes_normal_stop'
            evidence = 'Correct final answer, but an explicitly unrelated code in the explanation fails the predeclared distinct-code rule.'
        else:
            category = 'target_present_correct_but_capped'
            evidence = 'Correct target code appears with no other distinct code, but output reaches the 256-token cap.'
        cases.append({
            'context_budget': q['context_budget'], 'task': q['task'],
            'sample': q['sample'], 'policy': q['policy'], 'answer': q['answer'],
            'category': category, 'output_evidence': evidence,
            'target_present': target_present, 'distinct_codes': codes,
            'original_correct': q['correct'], 'hit_output_limit': q['hit_output_limit'],
            'generated_tokens': q['generated_tokens'], 'stop_id': q['stop_id'],
            'prediction': q['prediction'], 'full_prediction': full['prediction'],
            'full_correct': full['correct'], 'full_generated_tokens': full['generated_tokens'],
            'prompt_sha256': q['prompt_sha256'],
        })
    assert len(cases) == 8
    assert all(c['full_correct'] for c in cases)
    by_context = {}
    for n in (32768, 131072):
        subset = [c for c in cases if c['context_budget'] == n]
        by_context[str(n)] = {
            'flagged_policy_rows': len(subset),
            'distinct_questions': len({(c['task'], c['sample']) for c in subset}),
            'categories': dict(Counter(c['category'] for c in subset)),
        }
    return {
        'run': str(run), 'events_sha256': hashlib.sha256(raw).hexdigest(),
        'quality_rows': len(quality), 'flagged_policy_rows': len(cases),
        'distinct_flagged_questions': len({(c['context_budget'], c['task'], c['sample']) for c in cases}),
        'by_context': by_context, 'cases': cases,
        'limits': [
            'Answer presence is diagnostic only; original scores and failed 1M gate remain unchanged.',
            'A capped continuation cannot be reconstructed from saved text. More tokens may or may not repair it.',
            'No selected block IDs, per-step attention mass or target-block coverage were saved.',
            'Missing-code claims are consistent with lost access but do not prove CPU history blocks were omitted.',
            'fact_positions are insertion positions in the source corpus token stream, not exact final chat-token offsets.',
            'Same seeds reuse entities/codes across lengths; these cases are not independent across lengths.',
            'Full prefill and first answer token are shared. This audits decode-only effects.',
        ],
        'next_decision': {
            'modify_selector_now': False,
            'reason': '128K flags do not demonstrate missing target facts; 32K has two unresolved second-hop failures.',
            'next_diagnostic_design': [
                'Record exact final-token spans for both target facts and per-layer/per-step selected-block coverage, offline only.',
                'Record first divergent generated token and distinguish answer correctness, extraneous codes, and normal termination.',
                'If a bounded GPU diagnostic is separately authorized, compare baseline and selection on identical inputs around the two 32K failures.',
                'Only if omission precedes failure and a controlled forced-coverage diagnostic repairs it, consider short-term block reuse or adaptive budget.',
                'If both facts remain covered, inspect attention approximation and generation drift before changing retrieval policy.',
            ],
        },
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.run), ensure_ascii=False, indent=2) + '\n')
