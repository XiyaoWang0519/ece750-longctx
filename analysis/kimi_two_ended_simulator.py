"""Predict two-ended CPU/GPU decode from archived whole-model measurements.

GPU time comes from measured GPU-only runs. The CPU rate comes from the rising
branch of archived fixed-share curves, T(s) = A + max(Bg(1-s), Bc s). Each layer
replays the production claim object in virtual time. The CPU kernel and fixed
overhead of the new scheduler have not been measured, so ``cpu_speed`` and
``overhead_ms`` are explicit scenario inputs. Full-history decode only.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

from kvoffload.kimi_two_ended import PacedGpuClaims, TwoEndedClaims


STEPS = 16
MLA_LAYERS = 7
THREADS = 6
MIN_SHARE_POINTS = 5
MIN_CONTEXT = 32768
GPU_TILE = 32768
CPU_TILE = 1024
CPU_SPEEDS = (.5, .75, 1., 1.5, 2.)
OVERHEADS_MS = (.25, .52, 1., 2., 4.)
SWEEP_STEP = 16384


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def fit_share_curve(shares, times):
    """Least-squares fit of T(s) = A + max(Bg(1-s), Bc s) with sorted branches."""
    order = np.argsort(shares)
    s, t = np.asarray(shares, dtype=float)[order], np.asarray(times, dtype=float)[order]
    best = None
    for split in range(1, len(s)):
        design = np.zeros((len(s), 3))
        design[:, 0] = 1
        design[:split, 1] = 1 - s[:split]
        design[split:, 2] = s[split:]
        beta = np.linalg.lstsq(design, t, rcond=None)[0]
        if beta[1] <= 0 or beta[2] <= 0:
            continue
        loss = float(((beta[0] + np.maximum(beta[1]*(1-s), beta[2]*s) - t)**2).sum())
        if best is None or loss < best[0]:
            best = (loss, float(beta[0]), float(beta[1]), float(beta[2]))
    return None if best is None else best[1:]


def held_out_errors(shares, times):
    errors = []
    for index, share in enumerate(shares):
        fitted = fit_share_curve(shares[:index] + shares[index+1:], times[:index] + times[index+1:])
        if fitted is not None:
            a, bg, bc = fitted
            errors.append(100*abs((a + max(bg*(1-share), bc*share))/times[index] - 1))
    return errors


def interpolate(anchors, n):
    points = sorted((int(x), float(y)) for x, y in anchors)
    if n < points[0][0] or n > points[-1][0]:
        raise ValueError(f'Context {n} lies outside calibrated range {points[0][0]}-{points[-1][0]}')
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= n <= x1:
            return y0 + (y1-y0)*(n-x0)/(x1-x0)
    return points[0][1]


def calibrate(paths_csv, trace_jsonl):
    with paths_csv.open(newline='') as file:
        rows = list(csv.DictReader(file))
    gpu = {int(r['context_tokens']): float(r['measured_training_total_ms']) for r in rows
           if r['config_name'] == 'absorbed-full' and int(r['threads']) == THREADS
           and int(r['key_tile']) == GPU_TILE and int(r['context_tokens']) >= MIN_CONTEXT}
    if len(gpu) < 2:
        raise ValueError('Need at least two GPU-only anchors')
    x, y = zip(*sorted(gpu.items()))
    slope, rest = np.polyfit(np.asarray(x, dtype=float), np.asarray(y, dtype=float), 1)
    if rest <= 0 or slope <= 0:
        raise ValueError('GPU-only anchors do not support a positive fixed and per-token cost')

    curves = {}
    for r in rows:
        share = float(r['cpu_share'])
        if (r['backend'], r['fraction'], r['execution'], r['prefetch']) == ('split', '1.0', 'concurrent', 'False') \
                and 0 < share < 1:
            curves.setdefault((int(r['context_tokens']), int(r['threads'])), {})[share] = \
                float(r['measured_training_total_ms'])
    errors = []
    cpu = {}
    for (n, threads), values in sorted(curves.items()):
        if len(values) < MIN_SHARE_POINTS:
            continue
        shares, times = list(values), list(values.values())
        errors += held_out_errors(shares, times)
        fitted = fit_share_curve(shares, times)
        if threads == THREADS and n >= MIN_CONTEXT and fitted is not None:
            cpu[n] = n/(fitted[2]/(STEPS*MLA_LAYERS))
    if len(cpu) < 2 or not errors:
        raise ValueError('Need fixed-share curves at two or more lengths')

    with trace_jsonl.open() as file:
        trace = next(row for row in map(json.loads, file) if row.get('event') == 'resident_trace'
                     and row['workload'] == 'train128k' and row['fraction'] == 1.
                     and row['execution'] == 'concurrent')
    spans = {}
    for span in trace['host_spans']:
        spans.setdefault(span['name'], []).append((span['end_ns'] - span['start_ns'])/1e6)
    overhead = statistics.median(spans['query_d2h']) + statistics.median(spans['partial_h2d_merge'])
    errors.sort()
    return dict(
        version='two-ended-prediction-v1',
        status='prediction_only_not_measured_on_two_ended_runtime',
        scope=dict(steps=STEPS, mla_layers=MLA_LAYERS, threads=THREADS, fraction=1., gpu_key_tile=GPU_TILE),
        rest_ms=float(rest),
        gpu_only_ms=sorted(gpu.items()),
        cpu_tokens_per_ms=sorted(cpu.items()),
        overhead_ms=overhead,
        share_curve_backtest=dict(held_out_points=len(errors), median_pct=statistics.median(errors),
                                  p95_pct=errors[int(.95*len(errors))], max_pct=errors[-1]),
        evidence={str(paths_csv): sha256(paths_csv), str(trace_jsonl): sha256(trace_jsonl)})


def simulate_layer(tokens, gpu_tile, cpu_tile, cpu_rate, gpu_rate, paced=False):
    """Replay one layer. GPU tile i is claimed when tile i-2 has completed."""
    if min(tokens, gpu_tile, cpu_tile) < 1 or cpu_rate <= 0 or gpu_rate <= 0:
        raise ValueError('Layer simulation needs positive sizes and rates')
    claims = TwoEndedClaims([(0, tokens)])
    pacer = PacedGpuClaims(claims, gpu_tile, cpu_tile, 1) if paced else None
    cpu_ms = 0.
    cpu_tokens = 0
    gpu_finish = []
    gpu_tokens = 0
    cpu_active = gpu_active = True
    while cpu_active or gpu_active:
        gpu_claim_at = 0. if len(gpu_finish) < 2 else gpu_finish[-2]
        if gpu_active and (not cpu_active or gpu_claim_at <= cpu_ms):
            spans = pacer.claim(gpu_claim_at) if paced else claims.claim_back(gpu_tile)
            if spans is None:
                gpu_active = False
                continue
            size = sum(end - begin for begin, end in spans)
            gpu_tokens += size
            gpu_finish.append((gpu_finish[-1] if gpu_finish else 0.) + size/gpu_rate)
        else:
            spans = claims.claim_front(cpu_tile)
            if spans is None:
                cpu_active = False
                continue
            size = sum(end - begin for begin, end in spans)
            cpu_tokens += size
            cpu_ms += size/cpu_rate
    return dict(cpu_tokens=cpu_tokens, gpu_tokens=gpu_tokens, cpu_ms=cpu_ms,
                gpu_ms=gpu_finish[-1] if gpu_finish else 0.)


def simulate_decode(model, context, cpu_speed=1., overhead_ms=None, cpu_tile=CPU_TILE):
    """The GPU rate is calibrated at GPU_TILE, so that block size is not a free input."""
    overhead = model['overhead_ms'] if overhead_ms is None else overhead_ms
    if cpu_speed <= 0 or overhead < 0:
        raise ValueError('CPU speed must be positive and overhead non-negative')
    gpu_only = interpolate(model['gpu_only_ms'], context)
    gpu_layer_ms = (gpu_only - model['rest_ms'])/(STEPS*MLA_LAYERS)
    if gpu_layer_ms <= 0:
        raise ValueError('Context is too short to separate MLA time from fixed model time')
    gpu_rate = (context + (STEPS+1)/2)/gpu_layer_ms
    cpu_rate = interpolate(model['cpu_tokens_per_ms'], context)*cpu_speed
    total = model['rest_ms']
    cpu_tokens = tokens_seen = 0
    gaps = []
    for step in range(STEPS):
        tokens = context + step + 1
        layer = simulate_layer(tokens, GPU_TILE, cpu_tile, cpu_rate, gpu_rate)
        total += MLA_LAYERS*(max(layer['cpu_ms'], layer['gpu_ms']) + overhead)
        cpu_tokens += layer['cpu_tokens']
        tokens_seen += tokens
        gaps.append(layer['cpu_ms'] - layer['gpu_ms'])
    return dict(context_tokens=context, cpu_speed=cpu_speed, overhead_ms=overhead,
                gpu_tile=GPU_TILE, cpu_tile=cpu_tile,
                gpu_only_ms=gpu_only, two_ended_ms=total, change_pct=100*(total/gpu_only - 1),
                balance_share_pct=100*cpu_tokens/tokens_seen,
                ideal_balance_share_pct=100*cpu_rate/(cpu_rate + gpu_rate),
                cpu_tokens_per_us=cpu_rate/1e3, gpu_tokens_per_us=gpu_rate/1e3,
                median_finish_gap_ms=statistics.median(gaps))


def context_grid(model):
    anchors = [n for n, _ in model['gpu_only_ms']]
    low, high = max(anchors[0], model['cpu_tokens_per_ms'][0][0]), min(anchors[-1], model['cpu_tokens_per_ms'][-1][0])
    return sorted({*range(low, high + 1, SWEEP_STEP), *(n for n in anchors if low <= n <= high), high})


def break_even_context(model, **scenario):
    """Shortest length from which two-ended stays faster, or None."""
    answer = None
    for context in reversed(context_grid(model)):
        if simulate_decode(model, context, **scenario)['change_pct'] >= 0:
            break
        answer = context
    return answer


def write_csv(path, rows):
    with path.open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sweep(model, output):
    output.mkdir()
    grid = context_grid(model)
    write_csv(output/'by-length.csv', [simulate_decode(model, n) for n in grid])
    anchors = [n for n, _ in model['gpu_only_ms'] if n in grid]
    sensitivity = []
    for n in anchors:
        for speed in CPU_SPEEDS:
            for overhead in OVERHEADS_MS:
                sensitivity.append(simulate_decode(model, n, speed, overhead))
    write_csv(output/'sensitivity.csv', sensitivity)
    # Same CPU rate at every tile: this isolates claim granularity, not cache effects.
    write_csv(output/'cpu-tile-granularity.csv', [simulate_decode(model, n, cpu_tile=cpu_tile) for n in anchors
                                                  for cpu_tile in (512, 1024, 2048, 4096)])
    guards = [dict(cpu_speed=speed, overhead_ms=overhead,
                   break_even_context=break_even_context(model, cpu_speed=speed, overhead_ms=overhead))
              for speed in CPU_SPEEDS for overhead in OVERHEADS_MS]
    write_csv(output/'break-even.csv', guards)
    summary = dict(model_version=model['version'], status=model['status'],
                   share_curve_backtest=model['share_curve_backtest'], overhead_ms=model['overhead_ms'],
                   central_break_even_context=break_even_context(model),
                   central=[simulate_decode(model, n) for n in anchors])
    with (output/'summary.json').open('x') as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    builder = actions.add_parser('calibrate')
    builder.add_argument('--paths', type=Path, required=True)
    builder.add_argument('--trace', type=Path, required=True)
    builder.add_argument('--output', type=Path, required=True)
    reader = actions.add_parser('predict')
    reader.add_argument('--model', type=Path, required=True)
    reader.add_argument('--context', type=int, required=True)
    reader.add_argument('--cpu-speed', type=float, default=1.)
    reader.add_argument('--overhead-ms', type=float)
    reader.add_argument('--cpu-tile', type=int, default=CPU_TILE)
    scanner = actions.add_parser('sweep')
    scanner.add_argument('--model', type=Path, required=True)
    scanner.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'calibrate':
        model = calibrate(args.paths, args.trace)
        with args.output.open('x') as file:
            json.dump(model, file, indent=2, allow_nan=False)
            file.write('\n')
        return
    model = json.loads(args.model.read_text())
    if args.action == 'sweep':
        sweep(model, args.output)
    else:
        print(json.dumps(simulate_decode(model, args.context, args.cpu_speed, args.overhead_ms,
                                         args.cpu_tile), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
