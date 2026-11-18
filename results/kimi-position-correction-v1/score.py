"""Score the prespecified fresh holdout using sealed, offline step predictions."""
import hashlib
import json
import math
import statistics
from pathlib import Path

CONFIG = 'split-f1.0-s0.0-serial-p0'


def score(directory):
    forecast = (directory / 'predictions.json').read_bytes()
    seal = hashlib.sha256(forecast).hexdigest()
    predictions = json.loads(forecast)['events']
    results = {}
    for threads in (1, 2):
        path = directory / f't{threads}.jsonl'
        with path.open() as handle:
            rows = [json.loads(line) for line in handle]
        assert rows[0]['args']['dataset'] == 'holdout' and rows[-1]['event'] == 'complete'
        assert rows[0]['predictor_sha256'] == seal and rows[0]['args']['threads'] == threads
        runs = [r for r in rows if r['event'] == 'trajectory']
        assert sorted(r['repeat'] for r in runs) == list(range(6))
        assert all(r['config']['name'] == CONFIG and r['n'] == 1048544 and
                   r['workload'] == 'fresh-1048544' for r in runs)
        assert len({r['logits_sha256'] for r in runs}) == 1
        xs = [[v['ms'] for v in r['samples']] for r in runs]
        assert all(len(x) == 32 and all(math.isfinite(v) and v > 0 for v in x) for x in xs)
        measured = list(map(statistics.median, zip(*xs)))
        all_times = sorted(v for x in xs for v in x)
        tail = statistics.quantiles(all_times, n=100, method='inclusive')[94]
        events = [e for e in predictions if e['request_id'] == f'full-t{threads}']
        assert [e['details']['step'] for e in events] == list(range(32))
        observed_gap = measured[29] - measured[22]
        result = dict(observed_gap_ms=observed_gap, logits_sha256=runs[0]['logits_sha256'])
        for model in ('v5', 'candidate'):
            correction = [e['details']['cpu_position_adjustment_ms'] if model == 'v5' else 0 for e in events]
            p50 = [e['duration_ms'] - c for e, c in zip(events, correction)]
            p95 = [e['operation_p95_ms'] - c for e, c in zip(events, correction)]
            errors = [abs(p / m - 1) for p, m in zip(p50, measured)]
            pass_steps = sum(e <= .15 for e in errors)
            gap = p50[29] - p50[22]
            e50 = abs(statistics.median(p50) / statistics.median(all_times) - 1)
            e95 = abs(statistics.median(p95) / tail - 1)
            et = abs(sum(p50) / statistics.median([sum(x) for x in xs]) - 1)
            result[model] = dict(p50_error=e50, p95_error=e95, total_error=et, steps_passed=pass_steps,
                                 original_path_gates_passed=e50 <= .1 and e95 <= .2 and et <= .1 and pass_steps >= 29,
                                 predicted_gap_ms=gap, absolute_gap_error_ms=abs(gap - observed_gap),
                                 gap_resolved=observed_gap > 0 and abs(gap - observed_gap) <= .15 * observed_gap)
        results[str(threads)] = result
    return results


if __name__ == '__main__':
    print(json.dumps(score(Path.cwd()), indent=2, allow_nan=False))
