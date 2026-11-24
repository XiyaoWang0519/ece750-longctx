"""Replay registered training traces and archive the configuration sweep."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys

import numpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.kimi_workload_simulator import DEFAULT_BUNDLE, TrainingModels


STEPS = 16
THREADS = (1, 2, 4, 6, 8, 12)
CONTEXTS = (4096, 32768, 65536, 131072, 262144, 524288, 1048544)
EXP = ROOT / 'results/kimi-config-sweep-20261118'
ORIGINAL = ROOT / 'results/kimi-expanded-20261104/final-independent-v5-20261117/local-decode-acceptance.json'
REPAIR = ROOT / 'results/kimi-step-repair-v2/result/evaluation.json'
REPAIR_RECEIPT = REPAIR.parents[1] / 'evidence.sha256'


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path, value):
    with path.open('x') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def predict_trace(bundle, trace):
    # Scope caching to one trace, so retained JSON scales with the largest trace.
    models = TrainingModels(bundle)
    rows = models.training_rows(trace, 'decode')
    args = rows[0]['args']
    threads = args['threads']
    trajectories = defaultdict(list)
    for row in rows:
        if row['event'] == 'trajectory':
            trajectories[row['workload'], row['config']['name']].append(row)

    records = []
    unsupported = []
    for (workload, name), repeats in sorted(trajectories.items()):
        conf = repeats[0]['config']
        prefix = repeats[0]['n']
        key = dict(trace=trace, workload=workload, context_tokens=prefix, threads=threads,
                   config_name=name, backend=conf['backend'], fraction=conf['fraction'],
                   cpu_share=conf['share'], execution=conf['execution'],
                   prefetch=conf['prefetch'], key_tile=conf['key_tile'], steps=STEPS)
        try:
            ops, n, details = models.decode_operations(
                dict(trace=trace, workload=workload, config_name=name, steps=STEPS))
        except ValueError as error:
            unsupported.append(dict(key, reason=str(error)))
            continue
        if n != prefix or details['threads'] != threads or details['config'] != conf:
            raise ValueError(f'Prediction metadata differs for {trace}, {workload}, {name}')
        medians = [op.p50_ms for op in ops]
        record = dict(key, predicted_total_ms=math.fsum(medians),
                      whole_profile_steps=sum(op.details.get('cost_source') == 'whole_model_training_profile'
                                              for op in ops))
        raw = dict(key, predicted_step_p50_ms=medians, predicted_step_p95_ms=[op.p95_ms for op in ops])
        # All predicted costs for this trace are computed before reading timing samples.
        records.append((record, raw, repeats))
    for record, raw, repeats in records:
        if (len(repeats) != args['repeats'] or len({r['repeat'] for r in repeats}) != len(repeats)
                or any(len(r['samples']) < STEPS or r['n'] != record['context_tokens']
                       for r in repeats)):
            raise ValueError(f'Invalid repeat coverage for {trace}, {record["config_name"]}')
        raw['measured_repeats'] = [
            dict(repeat=r['repeat'], step_ms=[s['ms'] for s in r['samples'][:STEPS]])
            for r in sorted(repeats, key=lambda row: row['repeat'])
        ]
        if any(not math.isfinite(t) or t <= 0 for r in raw['measured_repeats'] for t in r['step_ms']):
            raise ValueError(f'Invalid repeat time for {trace}, {record["config_name"]}')
        totals = [math.fsum(r['step_ms']) for r in raw['measured_repeats']]
        observed = statistics.median(totals)
        record.update(repeats=len(totals), measured_training_total_ms=observed,
                      measured_training_min_ms=min(totals), measured_training_max_ms=max(totals),
                      predicted_relative_error=record['predicted_total_ms']/observed-1)
    return records, unsupported


def pick(rows, field):
    return min(rows, key=lambda row: (row[field], row['config_name']), default=None)


def primary_trace(trace):
    name = Path(trace).parent.name
    return name.startswith(('calibration-short-', 'calibration-mid-', 'calibration-1m-', 'gap-cache-')) \
        and name != 'calibration-short-t8-repeat-r1'


def rank(paths):
    groups = defaultdict(list)
    for row in paths:
        groups[row['trace'], row['workload'], row['context_tokens'], row['threads'], row['fraction']].append(row)
    ranked = []
    for (trace, workload, n, threads, fraction), candidates in groups.items():
        split = [r for r in candidates if r['backend'] == 'split']
        if not split:
            continue
        predicted = 'predicted_total_ms'
        measured = 'measured_training_total_ms'
        winner = pick(split, predicted)
        measured_winner = pick(split, measured)
        runner_up = pick([r for r in split if r is not winner], predicted)
        result = dict(trace=trace, workload=workload, context_tokens=n, threads=threads,
                      fraction=fraction, primary=primary_trace(trace), split_paths=len(split),
                      winner=winner['config_name'], winner_cpu_share=winner['cpu_share'],
                      winner_execution=winner['execution'], winner_prefetch=winner['prefetch'],
                      winner_predicted_ms=winner[predicted], winner_training_ms=winner[measured],
                      measured_training_winner=measured_winner['config_name'],
                      measured_training_winner_cpu_share=measured_winner['cpu_share'],
                      measured_training_winner_ms=measured_winner[measured],
                      training_choice_regret=winner[measured]/measured_winner[measured]-1,
                      runner_up_gap=None if runner_up is None else runner_up[predicted]/winner[predicted]-1)
        for label, subset in (
            ('cpu0', [r for r in split if r['cpu_share'] == 0]),
            ('cpu100', [r for r in split if r['cpu_share'] == 1]),
            ('mixed', [r for r in split if 0 < r['cpu_share'] < 1]),
            ('reference', [r for r in candidates if r['backend'] == ('absorbed' if fraction == 1 else 'selected')]),
        ):
            best = pick(subset, predicted)
            if best is None:
                continue
            result[f'{label}_config'] = best['config_name']
            result[f'{label}_predicted_ms'] = best[predicted]
            result[f'{label}_training_ms'] = best[measured]
            result[f'predicted_reduction_vs_{label}'] = 1-winner[predicted]/best[predicted]
            result[f'training_reduction_vs_{label}'] = 1-winner[measured]/best[measured]
            if label == 'mixed':
                result['best_mixed_cpu_share'] = best['cpu_share']
        if 'cpu0_predicted_ms' in result and 'cpu100_predicted_ms' in result:
            end_ms = min(result['cpu0_predicted_ms'], result['cpu100_predicted_ms'])
            result['predicted_reduction_vs_best_endpoint'] = 1-winner[predicted]/end_ms
            if 'mixed_predicted_ms' in result:
                result['predicted_mixed_reduction_vs_best_endpoint'] = 1-result['mixed_predicted_ms']/end_ms
        ranked.append(result)
    return ranked


def independent_decisions(out, seals):
    original = json.loads(ORIGINAL.read_text())
    repair = json.loads(REPAIR.read_text())
    if (original['predictor_sha256'] != seals['decode']['sha256']
            or repair['candidate_sha256'] != seals['whole_step_profile']['sha256']):
        raise ValueError('Independent checks used different predictor versions')
    if len(original['paths']) != 792 or len(original['decisions']) != 8 or len(repair['results']) != 8:
        raise ValueError('Independent check coverage changed')
    decisions = []
    for row in original['decisions']:
        decisions.append(dict(context_tokens=row['n'], fraction=row['fraction'],
                              predicted_choice=row['chosen']['config']['name'],
                              predicted_threads=row['chosen']['threads'],
                              measured_choice=row['best']['config']['name'],
                              measured_threads=row['best']['threads'], regret=row['regret'],
                              passed=row['passed']))
    write_csv(out/'independent-v5-decisions.csv', decisions)
    write_json(out/'independent-v5-scores.json', original)
    write_json(out/'independent-repair-scores.json', repair)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir()
    bundle = json.loads(DEFAULT_BUNDLE.read_text())
    models = TrainingModels(bundle)
    traces = models.decode['training']
    paths = []
    skipped = []
    with (out/'steps.jsonl.gz').open('xb') as dest, gzip.GzipFile(fileobj=dest, filename='', mode='wb', mtime=0) as archive:
        for entry in traces:
            records, unsupported = predict_trace(bundle, entry['path'])
            for record, raw, _ in records:
                archive.write((json.dumps(raw, separators=(',', ':'), allow_nan=False)+'\n').encode())
                paths.append(record)
            skipped.extend(unsupported)
            print(f'{Path(entry["path"]).parent.name}: {len(records)} predictions, {len(unsupported)} unsupported', flush=True)
    ranked = rank(paths)
    primary = [r for r in ranked if r['primary']]
    expected = {(n, t, f) for n in CONTEXTS for t in THREADS for f in (.1, 1.)}
    observed = {(r['context_tokens'], r['threads'], r['fraction']) for r in primary}
    if len(primary) != len(expected) or observed != expected:
        raise ValueError('Primary grid is incomplete or duplicates cells')
    if any('predicted_reduction_vs_best_endpoint' not in r for r in primary):
        raise ValueError('Primary cell lacks a split endpoint')
    write_csv(out/'paths.csv', paths)
    write_csv(out/'all-decisions.csv', ranked)
    write_csv(out/'primary-grid.csv', primary)
    write_json(out/'unsupported.json', skipped)
    independent_decisions(out, models.seals)
    inputs = [DEFAULT_BUNDLE, ORIGINAL, REPAIR, REPAIR_RECEIPT, EXP/'PROTOCOL.md', Path(__file__).resolve(),
              ROOT/'analysis/kimi_workload_simulator.py']
    write_json(out/'manifest.json', dict(
        git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        python=platform.python_version(), numpy=numpy.__version__, execution_platform=platform.platform(),
        tested_hardware=models.decode['hardware'], steps=STEPS, models=models.seals, training_inputs=traces,
        inputs={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        files={p.name:sha(p) for p in sorted(out.iterdir())}, predictions=len(paths), unsupported=len(skipped),
        trace_decisions=len(ranked), primary_decisions=len(primary)))


if __name__ == '__main__':
    main()
