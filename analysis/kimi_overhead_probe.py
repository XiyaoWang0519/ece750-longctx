"""Summarize the split-overhead probe from its raw JSONL record."""
import argparse
import json
from pathlib import Path
import statistics

from analysis.kimi_two_ended_simulator import fit_share_curve


STEPS = 16
MLA_LAYERS = 7
REPEATS = 6
CONTROL = 'gpu-only'
SYNC = 'gpu-only-sync-after-mla'


def read_rows(path):
    with path.open() as file:
        rows = [json.loads(line) for line in file]
    if not rows or rows[0]['event'] != 'started' or rows[-1]['event'] != 'complete':
        raise ValueError(f'Incomplete probe record {path}')
    return rows


def timeline(profile):
    """Per-layer host and GPU durations for one profile record."""
    marks = {(m['step'], m['layer'], m['point']): m for m in profile['layers']}
    layers = sorted({(m['step'], m['layer']) for m in profile['layers']})
    result = dict(mla_host=[], mla_gpu=[], between_host=[], between_gpu=[], host_lead=[])
    for index, (step, layer) in enumerate(layers):
        entry, leave = marks[step, layer, 'entry'], marks[step, layer, 'exit']
        result['mla_host'].append(leave['host_ms'] - entry['host_ms'])
        result['mla_gpu'].append(leave['gpu_ms'] - entry['gpu_ms'])
        result['host_lead'].append(leave['gpu_ms'] - leave['host_ms'])
        if index + 1 < len(layers) and layers[index + 1][0] == step:
            following = marks[step, layers[index + 1][1], 'entry']
            result['between_host'].append(following['host_ms'] - leave['host_ms'])
            result['between_gpu'].append(following['gpu_ms'] - leave['gpu_ms'])
    return result


def profile_summary(records):
    merged, stages = {}, {}
    for record in records:
        for key, values in timeline(record).items():
            merged.setdefault(key, []).extend(values)
        for stage in record['stages']:
            stages.setdefault(stage['name'], []).append(stage['end_ms'] - stage['start_ms'])
    return dict(**{f'{key}_ms': statistics.median(values) for key, values in merged.items() if values},
                stages_ms={name: statistics.median(values) for name, values in sorted(stages.items())})


def summarize(rows):
    start = rows[0]
    times = {}
    for row in rows:
        if row['event'] == 'measurement' and row['repeat'] >= 0:
            times.setdefault(row['case'], {})[row['repeat']] = row['total_ms']
    names = [case['name'] for case in start['cases']]
    if set(times) != set(names) or any(sorted(v) != list(range(REPEATS)) for v in times.values()):
        raise ValueError('Probe does not contain every case and repeat')
    control = times[CONTROL]
    control_ms = statistics.median(control.values())
    layers = STEPS*MLA_LAYERS
    cases = {}
    for name in names:
        changes = [100*(times[name][r]/control[r] - 1) for r in range(REPEATS)]
        cases[name] = dict(median_ms=statistics.median(times[name].values()),
                           median_change_pct=statistics.median(changes),
                           faster_rounds=sum(change < 0 for change in changes))
    shares = {case['share']: case['name'] for case in start['cases']
              if case['schedule'] == 'fixed' and case['share'] > 0}
    fitted = fit_share_curve(list(shares), [cases[name]['median_ms'] for name in shares.values()])
    curve = None
    if fitted is not None:
        a, bg, bc = fitted
        curve = dict(fixed_ms=a, gpu_branch_ms=bg, cpu_branch_ms=bc,
                     balance_share_pct=100*bg/(bg + bc),
                     fixed_penalty_ms_per_layer=(a + bg - control_ms)/layers,
                     best_time_ms=a + bg*bc/(bg + bc))
    profiles = {}
    for row in rows:
        if row['event'] == 'stage_profile':
            profiles.setdefault(row['case'], []).append(row)
    comparisons = {row['candidate']: {k: row[k] for k in ('bit_equal', 'relative_l2', 'argmax_matches')}
                   for row in rows if row['event'] == 'numerical_comparison'}
    return dict(control_ms=control_ms, cases=cases,
                hidden_host_work_ms_per_layer=(cases[SYNC]['median_ms'] - control_ms)/layers,
                share_curve=curve, numerics=comparisons,
                profiles={name: profile_summary(records) for name, records in profiles.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measure', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(read_rows(args.measure))
    with args.output.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write('\n')


if __name__ == '__main__':
    main()
