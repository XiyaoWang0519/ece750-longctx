"""Validate paired component measurements; never infer whole-model speedup."""
import argparse
import json
import math
from pathlib import Path
import statistics


def summarize(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert events[-1]['event'] == 'experiment_complete', 'Incomplete probe'
    kernel = [e for e in events if e['event'] == 'flash_kernel_passed']
    assert len(kernel) == 1 and kernel[0]['relative_l2'] <= .02 and kernel[0]['lse_max_abs'] <= .03
    checks = [e for e in events if e['event'] == 'numerical_passed']
    assert len(checks) == 2 and {e['history_tokens'] for e in checks} == {8192, 32768}
    assert all(e['relative_l2'] <= .02 and e['counters']['flash_tiles'] > 0 for e in checks)
    rows = [e for e in events if e['event'] == 'performance']
    expected = {(length, repeat, backend) for length in (8192, 32768) for repeat in range(3)
                for backend in ('reference', 'flash_tiled')}
    assert len(rows) == 12 and {(e['history_tokens'], e['repeat'], e['backend']) for e in rows} == expected
    assert all(math.isfinite(e['seconds']) and e['seconds'] > 0 and e['query_tokens'] == 512 for e in rows)
    pairs = []
    for length in (8192, 32768):
        for repeat in range(3):
            pair = {e['backend']: e for e in rows if e['history_tokens'] == length and e['repeat'] == repeat}
            pairs.append({'history_tokens': length, 'repeat': repeat,
                          'speedup': pair['reference']['seconds'] / pair['flash_tiled']['seconds']})
    return {'status': 'COMPLETE', 'component_only': True, 'performance_rows_validated': 12,
            'flash_kernel_check': kernel[0], 'numerical_checks': checks, 'pairs': pairs,
            'median_component_speedup': {str(n): statistics.median(p['speedup'] for p in pairs if p['history_tokens'] == n)
                                         for n in (8192, 32768)},
            'measurements': rows, 'full_model_quality_validated': False,
            'real_1M_prefill_speedup_measured': False,
            'limitations': ['Synthetic Q/KV with real projection weights; no full model resident.',
                            'Timing includes component H2D, expansion, attention, merge; excludes KDA/MoE and full checkpoint.',
                            'Full-model memory headroom, BF16 routing drift and 1M task quality remain unvalidated.']}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = summarize(args.events)
    with args.output.open('x') as f:
        f.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
