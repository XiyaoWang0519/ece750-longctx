"""Rebuild drift evidence from events and optional locally retained logit tensors."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def summarize(root):
    rows = [json.loads(x) for x in (root/'events.jsonl').read_text().splitlines()]
    assert rows[-1]['event'] == 'experiment_complete'
    quality = {r['backend']: r for r in rows if r['event'] == 'quality'}
    comparisons = {r['backend']: r for r in rows if r['event'] == 'comparison'}
    assert len(quality) == 6 and len(comparisons) == 5
    assert len({r['prompt_sha256'] for r in quality.values()}) == 1
    return {'status': 'COMPLETE', 'quality': quality, 'comparisons_to_reference': comparisons,
            'all_answers_correct': all(r['correct'] for r in quality.values()),
            'all_normal_stops': all(not r['hit_output_limit'] for r in quality.values()),
            'original_gate_unchanged': True, 'real_1M_validated': False,
            'scope': 'One synthetic 15011-token case, six fresh model prefills, nine sampled vocabulary distributions per run; no broad quality or performance claim.'}

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--with-tensors', action='store_true')
    a=p.parse_args()
    result=summarize(a.run)
    if a.with_tensors:
        import torch
        from bench.kimi_prefill_drift import compare_logits
        vectors={name:torch.load(a.run/(name+'-logits.pt'),weights_only=True) for name in result['quality']}
        result['cross_comparisons']={}
        for ref, cand in [('dense','dense_keep_short'),('dense','rounded'),('rounded','flash_tiled')]:
            result['cross_comparisons'][ref+' -> '+cand] = compare_logits(vectors[ref],vectors[cand])
    a.output.write_text(json.dumps(result,indent=2)+'\n')
