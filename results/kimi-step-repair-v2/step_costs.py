"""Freeze per-length whole-step costs on training data and score a disjoint prompt."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

PREFIX = 1048544
PARTS = ('a1', 'b1', 'b2')
BASE = Path(__file__).resolve().parent
HOLD_TEXT = '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def quantile(values, q):
    values = sorted(values)
    at = (len(values) - 1) * q
    return values[int(at)] + (at % 1) * (values[math.ceil(at)] - values[int(at)])


def events(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def capture(dataset):
    rows = list(events(BASE / f'{dataset}-a' / 'capture.jsonl'))
    require(rows[-1]['event'] == 'complete', 'Incomplete capture')
    (source,) = [r for r in rows if r['event'] == 'input']
    (state,) = [r for r in rows if r['event'] == 'captured']
    require(state['n'] == PREFIX and source['total_tokens'] == PREFIX + 32, 'Wrong prefix size')
    require((source['corpus_sha256'] == HOLD_TEXT) == (dataset == 'holdout'), 'Wrong corpus')
    return {k: source[k] for k in ('corpus_sha256', 'token_sha256')} | {'prefix_sha256': state['sha256']}


def load(dataset, seal):
    paths, measurements = {}, {}
    for part in PARTS:
        path = BASE / f'{dataset}-{part[0]}' / f'{part}.jsonl'
        configs_path = BASE / f'{part}.json'
        configs = json.loads(configs_path.read_text())
        by_name = {c['name']: c for c in configs}
        threads = int(part[1])
        cases = {}
        logits = {}
        checked = set()
        markers = []
        for row in events(path):
            event = row['event']
            markers.append(event)
            if event == 'started':
                args = row['args']
                require((args['dataset'], args['threads'], args['steps'], args['repeats']) ==
                        (dataset, threads, 32, 6), 'Invalid dataset or run settings')
                require(row['predictor_sha256'] == seal and row['configs_sha256'] == sha(configs_path),
                        'Predictor/config mismatch')
            if event not in ('trajectory', 'numeric_reference'):
                continue
            c = row['config']
            name = c['name']
            require(c == by_name[name] and row['n'] == PREFIX and row['workload'] == f'{dataset}-{PREFIX}',
                    'Wrong workload or configuration')
            if event == 'numeric_reference':
                require(row['comparison']['bit_equal'] and name not in checked, 'Numeric reference failure')
                checked.add(name)
                continue
            key = (name, row['repeat'])
            require(key not in cases, 'Duplicate trajectory')
            values = [s['ms'] for s in row['samples']]
            require(len(values) == 32 and all(math.isfinite(v) and v > 0 for v in values)
                    and math.isclose(sum(values), row['total_ms']), 'Invalid step timings')
            cases[key] = values
            require(logits.setdefault(name, row['logits_sha256']) == row['logits_sha256'], 'Logits drift')
        require(markers[0] == 'started' and markers[-1] == 'complete' and markers.count('started') == 1,
                'Incomplete run')
        require(set(cases) == {(name, r) for name in by_name for r in range(6)}, 'Incorrect coverage')
        require(checked == {c['name'] for c in configs if c['prefetch'] or c['execution'] == 'concurrent'},
                'Missing arithmetic reference')
        paths[str(path.relative_to(BASE))] = sha(path)
        for name, config in by_name.items():
            key = f'{threads}/{name}'
            require(key not in measurements, 'Configuration repeated across parts')
            measurements[key] = (config, [cases[name, r] for r in range(6)])
    require(len(measurements) == 8, 'Expected eight configurations')
    return paths, measurements


def summarize(runs):
    return dict(p50_ms=list(map(statistics.median, zip(*runs))),
                p95_ms=[quantile(step, .95) for step in zip(*runs)])


def freeze():
    source = capture('train')
    paths, data = load('train', None)
    rows = {key: dict(config=c, **summarize(runs)) for key, (c, runs) in data.items()}
    return dict(schema_version=1, dataset='train', prefix=PREFIX, training=paths,
                capture=source, base_sha256='17c18a5ed94b0c913e17215e4b791720b38f75fed26c8801bae5c4e6fc33a0c4',
                paths=rows)


def score():
    model_path = BASE / 'candidate.json'
    model = json.loads(model_path.read_text())
    require(model['dataset'] == 'train', 'Invalid frozen candidate')
    source = capture('holdout')
    require(all(source[k] != v for k, v in model['capture'].items()), 'Reused training input')
    evidence, data = load('holdout', sha(model_path))
    require(data.keys() == model['paths'].keys(), 'Independent coverage mismatch')
    results = {}
    for key, (config, runs) in data.items():
        profile = model['paths'][key]
        require(profile['config'] == config, 'Config mismatch')
        samples = [v for run in runs for v in run]
        medians = summarize(runs)['p50_ms']
        p50, p95 = profile['p50_ms'], profile['p95_ms']
        e50 = abs(statistics.median(p50) / statistics.median(samples) - 1)
        e95 = abs(statistics.median(p95) / quantile(samples, .95) - 1)
        et = abs(sum(p50) / statistics.median(list(map(sum, runs))) - 1)
        good = sum(abs(v / actual - 1) <= .15 for v, actual in zip(p50, medians))
        observed = medians[29] - medians[22]
        predicted = p50[29] - p50[22]
        results[key] = dict(p50_error=e50, p95_error=e95, total_error=et, steps_passed=good,
                            passed=e50 <= .10 and e95 <= .20 and et <= .10 and good >= 29,
                            predicted_gap_ms=predicted, measured_gap_ms=observed,
                            gap_resolved=observed > 0 and abs(predicted-observed) <= .15 * observed,
                            predicted_total=sum(p50), measured_total=statistics.median(list(map(sum,runs))))
    regrets = {}
    for threads in (1, 2):
        group = [v for k,v in results.items() if k.startswith(f'{threads}/')]
        best = min(group, key=lambda r:r['predicted_total'])
        regrets[str(threads)] = best['measured_total'] / min(v['measured_total'] for v in group) - 1
    target = '1/split-f1.0-s0.0-serial-p0'
    return dict(scoped_pass=all(v['passed'] for v in results.values()) and
                results[target]['gap_resolved'] and max(regrets.values()) <= .05,
                capture=source, measurements=evidence, candidate_sha256=sha(model_path),
                within_targeted_set_regret=regrets, results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('freeze', 'score'))
    action = parser.parse_args().action
    result = freeze() if action == 'freeze' else score()
    with (BASE / ('candidate.json' if action == 'freeze' else 'evaluation.json')).open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
