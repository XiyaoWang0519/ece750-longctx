"""Fit and screen measured decode paths using the repaired Kimi runtime."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


STEPS = 16
REPEATS = 6
GAIN_GATE_PCT = 3.
TRAIN_LENGTHS = (32768, 131072)
LEGACY_LENGTH = 524288
FRACTIONS = (.1, 1.)


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read_rows(path):
    with path.open() as file:
        rows = [json.loads(line) for line in file]
    if not rows or rows[0]['event'] != 'started' or rows[-1]['event'] != 'complete':
        raise ValueError(f'Incomplete benchmark {path}')
    return rows


def config_key(config):
    return tuple(config[k] for k in ('backend', 'fraction', 'share', 'execution', 'prefetch', 'key_tile'))


def write_json(path, data):
    with path.open('x') as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write('\n')


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def group_measurements(rows, expected, event, parser):
    records = {}
    for raw in rows:
        if raw['event'] != event or raw['repeat'] < 0:
            continue
        record = parser(raw)
        if record is None:
            continue
        n, config, payload = record
        key = (n, config_key(config), raw['repeat'])
        samples = [s['ms'] for s in raw['samples']]
        if key in records or len(samples) != STEPS or any(not math.isfinite(t) or t <= 0 for t in samples):
            raise ValueError(f'Invalid or duplicate samples for {key}')
        if not math.isclose(math.fsum(samples), raw['total_ms'], rel_tol=1e-12):
            raise ValueError(f'Invalid total for {key}')
        if not isinstance(payload, int) or payload < 0:
            raise ValueError(f'Invalid payload for {key}')
        records[key] = dict(repeat=raw['repeat'], total_ms=raw['total_ms'], payload=payload,
                            logits_sha256=raw['logits_sha256'])
    wanted = {(n, config_key(c), r) for n, configs in expected.items() for c in configs
              for r in range(REPEATS)}
    if set(records) != wanted:
        raise ValueError(f'Benchmark matrix mismatch, {len(wanted-set(records))} missing, '
                         f'{len(set(records)-wanted)} extra')
    result = []
    for n, configs in sorted(expected.items()):
        for config in configs:
            repeats = [records[n, config_key(config), r] for r in range(REPEATS)]
            if len({r['logits_sha256'] for r in repeats}) != 1:
                raise ValueError(f'Logits drift at {n}, {config["name"]}')
            times = [r['total_ms'] for r in repeats]
            result.append(dict(n=n, config=config, median_ms=statistics.median(times),
                               payload_bytes=statistics.median(r['payload'] for r in repeats),
                               repeat_ms=times))
    return result


def check_environment(rows, dataset):
    start = rows[0]
    args = start['args']
    if (args['dataset'] != dataset or args['steps'] != STEPS or args['repeats'] != REPEATS
            or args['threads'] != 6 or args['index_format'] != 'bf16_exact'):
        raise ValueError('Unexpected environment or dataset')
    return start


def runtime_seals(path):
    with path.open() as file:
        entries = [line.strip().split(maxsplit=1) for line in file if line.strip()]
    kernels = {name.removeprefix('./'):digest for digest,name in entries if 'kvoffload/' in name}
    if not kernels:
        raise ValueError(f'Missing runtime source hashes in {path}')
    return kernels


def environment(rows):
    start = rows[0]
    return dict(torch=start.get('torch_version', start.get('torch')), cuda=start['cuda'],
                revision=next(r['revision'] for r in rows if r['event']=='model_loaded'))


def current_records(rows, expected):
    by_key = {config_key(c): c['name'] for configs in expected.values() for c in configs}

    def parse(raw):
        c = raw['config']
        if by_key.get(config_key(c)) != c['name']:
            raise ValueError('Unknown configuration')
        return raw['n'], c, raw['logical_kv_h2d_bytes']

    return group_measurements(rows, expected, 'trajectory', parse)


def repaired_512k(path, configs):
    rows = read_rows(path)
    start = rows[0]
    if start['steps'] != STEPS or start['repeats'] != REPEATS or start['threads'] != 6:
        raise ValueError('Mismatched archived 512K protocol')
    by_key = {config_key(c): c for c in configs}
    crosswalk = {}
    for tile in (4096, 32768):
        crosswalk[f'existing-gpu-{tile}'] = by_key['absorbed', 1., 0., 'serial', False, tile]
        crosswalk[f'new-0pct-{tile}'] = by_key['split', 1., 0., 'serial', False, tile]
        crosswalk[f'new-25pct-{tile}'] = by_key['split', 1., .25, 'concurrent', False, tile]
    full_payload = {(r['repeat'], r['case']): r['split_metrics']['kv_h2d_bytes']
                    for r in rows if r['event'] == 'measurement' and r['case'].startswith('new-0pct-')}

    def parse(raw):
        case = raw['case']
        if case not in crosswalk:
            return None
        c = crosswalk[case]
        metrics = raw['split_metrics']
        payload = metrics['kv_h2d_bytes'] if metrics else full_payload[raw['repeat'], f'new-0pct-{c["key_tile"]}']
        return raw['context_tokens'], c, payload

    return group_measurements(rows, {LEGACY_LENGTH:list(crosswalk.values())}, 'measurement', parse)


def latency_at(anchors, n):
    for index, right in enumerate(anchors):
        if right['n'] == n:
            return right['median_ms'], right['payload_bytes'], n, n
        if right['n'] > n:
            if index == 0:
                return None
            left = anchors[index-1]
            part = (n-left['n'])/(right['n']-left['n'])
            values = [left[k] + part*(right[k]-left[k]) for k in ('median_ms', 'payload_bytes')]
            return *values, left['n'], right['n']
    return None


def rank_paths(candidates, n, fraction):
    paths = []
    for candidate in candidates:
        c = candidate['config']
        if c['fraction'] != fraction:
            continue
        projected = latency_at(candidate['anchors'], n)
        if projected is None:
            continue
        time, payload, left, right = projected
        paths.append(dict(config=c, predicted_ms=time, logical_kv_h2d_bytes=payload,
                          anchor_lo=left, anchor_hi=right))
    return sorted(paths, key=lambda r: (r['predicted_ms'], r['config']['name']))


def sweep(model):
    all_paths = []
    winners = []
    for n in range(TRAIN_LENGTHS[0], LEGACY_LENGTH+1, 4096):
        for fraction in FRACTIONS:
            paths = rank_paths(model['candidates'], n, fraction)
            if not paths:
                continue
            gpu = [p for p in paths if p['config']['share'] == 0.]
            cpu = [p for p in paths if p['config']['share'] > 0.]
            if not gpu or not cpu:
                continue
            for row in paths:
                all_paths.append(dict(n=n, **row['config'], **{k:v for k,v in row.items() if k!='config'}))
            g, c = gpu[0], cpu[0]
            gain = 100*(1-c['predicted_ms']/g['predicted_ms'])
            winners.append(dict(n=n, fraction=fraction, cpu_gain_pct=gain,
                                gpu_best=g['config']['name'], cpu_best=c['config']['name'],
                                cpu_share=c['config']['share'], gpu_ms=g['predicted_ms'], cpu_ms=c['predicted_ms'],
                                gpu_paths=len(gpu), cpu_paths=len(cpu), near_tie=abs(gain)<GAIN_GATE_PCT,
                                source='measured_anchor' if all(p['anchor_lo']==n==p['anchor_hi'] for p in paths)
                                else 'interpolation'))
    return winners, all_paths


def shortlist(model, winners):
    # Test the closest candidates with a fresh prefix in each measured budget.
    # Also check the long full-history region, capping this run at 256K.
    groups = (
        [r for r in winners if r['fraction']==fraction and TRAIN_LENGTHS[0]<r['n']<TRAIN_LENGTHS[1]]
        for fraction in FRACTIONS)
    possible = list(groups) + [[r for r in winners if r['fraction']==1. and TRAIN_LENGTHS[1]<r['n']<=262144]]
    targets = []
    for rows in possible:
        target = max(rows, key=lambda r: (r['cpu_gain_pct'], -r['n']))
        n, fraction = target['n'], target['fraction']
        paths = rank_paths(model['candidates'], n, fraction)
        gpu = [p for p in paths if p['config']['share']==0.][:2]
        cpu = [p for p in paths if p['config']['share']>0.][:2]
        targets.append(dict(n=n, fraction=fraction, predicted_gain_pct=target['cpu_gain_pct'],
                            candidates=gpu+cpu))
    return targets


def observed_outcomes(records):
    grouped = {}
    for row in records:
        grouped.setdefault((row['n'], row['config']['fraction']), []).append(row)
    outcomes = []
    for (n,fraction), group in sorted(grouped.items()):
        ranked = sorted(group, key=lambda r: (r['median_ms'], r['config']['name']))
        gpu = next(r for r in ranked if r['config']['share']==0.)
        cpu = next(r for r in ranked if r['config']['share']>0.)
        gains = [100*(1-b/a) for a,b in zip(gpu['repeat_ms'], cpu['repeat_ms'])]
        gain = statistics.median(gains)
        outcomes.append(dict(n=n, fraction=fraction, gpu_best=gpu['config']['name'],
                             cpu_best=cpu['config']['name'], cpu_share=cpu['config']['share'],
                             gpu_ms=gpu['median_ms'], cpu_ms=cpu['median_ms'],
                             cpu_gain_pct=gain, min_paired_gain_pct=min(gains),
                             max_paired_gain_pct=max(gains), wins=sum(x>0 for x in gains),
                             confirmed_gain=min(gains)>0 and gain>GAIN_GATE_PCT,
                             kv_reduction_pct=100*(1-cpu['payload_bytes']/gpu['payload_bytes'])))
    return outcomes


def fit(args):
    calibration = read_rows(args.calibration)
    check_environment(calibration, 'train')
    configs = json.loads(args.configs.read_text())
    if sha256(args.configs) != calibration[0]['configs_sha256']:
        raise ValueError('Unexpected calibration config SHA')
    calibration_source = args.calibration.parent/'source.sha256'
    archive_source = args.archive512.parent/'source.sha256'
    kernels = runtime_seals(calibration_source)
    if kernels != runtime_seals(archive_source) or environment(calibration) != environment(read_rows(args.archive512)):
        raise ValueError('Archived 512K results use a different runtime or model checkpoint')
    records = current_records(calibration, {n:configs for n in TRAIN_LENGTHS})
    records += repaired_512k(args.archive512, configs)
    groups = {}
    for row in records:
        c = row['config']
        groups.setdefault(config_key(c), dict(config=c, anchors=[]))['anchors'].append(row)
    model = dict(version='repaired-ranges-v1', steps=STEPS, repeats=REPEATS, threads=6,
                 environment=environment(calibration), runtime_sha256=kernels,
                 evidence={str(p):sha256(p) for p in (args.calibration,args.archive512,args.configs,
                                                      calibration_source,archive_source)},
                 candidates=list(groups.values()))
    out = args.output
    out.mkdir()
    write_json(out/'model.json',model)
    winners, paths = sweep(model)
    write_csv(out/'sweep.csv',winners)
    write_csv(out/'candidate-predictions.csv',paths)
    write_csv(out/'calibration-observed.csv', observed_outcomes(records))
    plan = dict(model_sha256=sha256(out/'model.json'), targets=shortlist(model,winners))
    write_json(out/'validation-plan.json',plan)


def evaluate(args):
    model_sha = sha256(args.model)
    model = json.loads(args.model.read_text())
    plan = json.loads(args.plan.read_text())
    if plan['model_sha256'] != model_sha:
        raise ValueError('Validation plan refers to a different model')
    seal = json.loads(args.seal.read_text())
    if seal != {'model_sha256':model_sha, 'plan_sha256':sha256(args.plan)}:
        raise ValueError('Validation seal mismatch')
    heldout = []
    for path in args.measure:
        rows = read_rows(path)
        start = check_environment(rows, 'holdout')
        if sha256(args.seal) != start['predictor_sha256']:
            raise ValueError('Holdout was not run with the frozen prediction seal')
        if environment(rows) != model['environment'] or runtime_seals(path.parent/'source.sha256') != model['runtime_sha256']:
            raise ValueError('Holdout ran on a different runtime or model checkpoint')
        heldout.extend(rows)
    expected = {}
    predictions = {}
    for target in plan['targets']:
        n = target['n']
        for p in target['candidates']:
            c = p['config']
            expected.setdefault(n,[]).append(c)
            predictions[n,config_key(c)] = p['predicted_ms']
    records = current_records(heldout,expected)
    outcomes = observed_outcomes(records)
    for result in outcomes:
        target = next(t for t in plan['targets'] if t['n']==result['n'] and t['fraction']==result['fraction'])
        result['predicted_cpu_gain_pct'] = target['predicted_gain_pct']
    path_errors = []
    for r in records:
        c = r['config']
        expected_ms = predictions[r['n'],config_key(c)]
        path_errors.append(dict(n=r['n'],**c,measured_ms=r['median_ms'],predicted_ms=expected_ms,
                                relative_error_pct=100*(expected_ms/r['median_ms']-1)))
    args.output.mkdir()
    write_csv(args.output/'validation-observed.csv',outcomes)
    write_csv(args.output/'validation-errors.csv',path_errors)


def predict(args):
    model = json.loads(args.model.read_text())
    ranked = rank_paths(model['candidates'], args.context, args.fraction)
    if not ranked:
        raise ValueError('No calibrated paths support this context and retrieval budget')
    print(json.dumps(dict(context_tokens=args.context, fraction=args.fraction,
                          decode_steps=model['steps'], paths=ranked), indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    builder = actions.add_parser('fit')
    for label in ('calibration','configs','archive512','output'):
        builder.add_argument('--'+label,type=Path,required=True)
    builder.set_defaults(run=fit)
    checker = actions.add_parser('evaluate')
    for label in ('model','plan','seal','output'):
        checker.add_argument('--'+label,type=Path,required=True)
    checker.add_argument('--measure',type=Path,nargs='+',required=True)
    checker.set_defaults(run=evaluate)
    reader = actions.add_parser('predict')
    reader.add_argument('--model',type=Path,required=True)
    reader.add_argument('--context',type=int,required=True)
    reader.add_argument('--fraction',type=float,choices=FRACTIONS,required=True)
    reader.set_defaults(run=predict)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
