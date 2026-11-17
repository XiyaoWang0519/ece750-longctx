"""Audit a completed bounded CPU split batch without changing its raw evidence."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def distribution(values):
    return dict(count=len(values), minimum=min(values), median=statistics.median(values),
                maximum=max(values)) if values else None


def summarize(run):
    if (run / 'coordinator-status').read_text().strip() != 'COMPLETE':
        raise ValueError('Batch did not complete; inspect its failure records')
    for line in (run / 'source.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Frozen source changed: {name}')
    components = rows(run / 'components.jsonl')
    model = rows(run / 'short-model.jsonl')
    profile = rows(run / 'profile.jsonl')
    cost = json.loads((run / 'cost-summary.json').read_text())
    if components[-1]['event'] != 'validation_complete' or model[-1]['event'] != 'validation_complete':
        raise ValueError('Incomplete component/model evidence')
    if profile[-1]['event'] != 'experiment_complete':
        raise ValueError('Incomplete profile evidence')
    cases = [row for row in components if row['event'] == 'component']
    if len(cases) != 12 or any(not row['finite'] for row in cases):
        raise ValueError('Component count/finite gate failed')
    model_rows = [row for row in model if row['event'] == 'model_decode']
    protocol = next(row for row in model if row['event'] == 'model_protocol')
    completion = next(row for row in model if row['event'] == 'model_validation_complete')
    if len(model_rows) != 5 or any(not row['finite'] for row in model_rows):
        raise ValueError('Whole-model count/finite gate failed')
    for row in model_rows:
        if set(row['cache_lengths'].values()) != {protocol['prompt_tokens'] + protocol['teacher_tokens']}:
            raise ValueError('Whole-model cache lengths disagree')
        if row['backend'] == 'split' and row['dispatch_count'] != len(row['cache_lengths']) * protocol['teacher_tokens']:
            raise ValueError('Split path was not entered at every MLA decode')
    measurements = [row for row in profile if row['event'] == 'measurement']
    for row in measurements:
        if statistics.median(row['samples_ms']) != row['median_ms']:
            raise ValueError('Raw samples disagree with stored median')
    config_keys = ('threads', 'context_tokens', 'block_size', 'retrieval_fraction')
    by_path = defaultdict(dict)
    for row in measurements:
        if 'cpu_share' in row:
            config = tuple(row[key] for key in config_keys)
            by_path[(row['operation'], config)][row['cpu_share']] = row
    best = []
    for (operation, config), candidates in by_path.items():
        if set(candidates) != {0., .25, .5, 1.}:
            raise ValueError('Missing measured CPU share')
        selected = min(candidates.values(), key=lambda row: row['median_ms'])
        best.append(dict(operation=operation, **dict(zip(config_keys, config)),
                         cpu_share=selected['cpu_share'], median_ms=selected['median_ms'],
                         zero_share_ms=candidates[0.]['median_ms'],
                         component_speedup=candidates[0.]['median_ms'] / selected['median_ms']))
    overlap = []
    for (operation, config), candidates in by_path.items():
        if operation != 'split_concurrent':
            continue
        serial = by_path[('split_serial', config)]
        overlap.extend(serial[share]['median_ms'] / candidates[share]['median_ms']
                       for share in (.25, .5))
    return dict(
        status='complete', source_verified=True, environment=profile[0]['environment'],
        protocol=json.loads((run / 'protocol.json').read_text()),
        component_cases=len(cases),
        component_max_relative_l2={dtype: max(row['relative_l2'] for row in cases if row['dtype'] == dtype)
                                   for dtype in {row['dtype'] for row in cases}},
        model=[{key: row[key] for key in ('backend', 'cpu_share', 'relative_l2', 'max_abs',
                                          'top1_agreement', 'top1_ids', 'dispatch_count')}
               for row in model_rows],
        split_top1_matches_absorbed=completion['split_top1_matches_absorbed'],
        profile_elapsed_seconds=profile[-1]['elapsed_seconds'],
        measurement_counts=dict(Counter(row['operation'] for row in measurements)),
        cost_validation={key: cost[key] for key in ('status', 'validation_count', 'validation_gate',
                                                   'mean_absolute_relative_error', 'max_absolute_relative_error')},
        observed_best_share_counts={operation: dict(Counter(str(row['cpu_share']) for row in best
                                                             if row['operation'] == operation))
                                    for operation in {row['operation'] for row in best}},
        observed_best=best, packed_serial_over_concurrent=distribution(overlap),
        limits=['best shares are observed component minima, not deployment recommendations',
                'teacher-forced 512-token-prefix check is not generated-answer quality or throughput',
                'packed overlap experiment differs from the serial contiguous-run model adapter',
                'synthetic selected blocks are not a measurement of fine10 selector cost',
                'no 1M run, default change, or whole-model acceleration claim'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.run)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write('\n')


if __name__ == '__main__':
    main()
