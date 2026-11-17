"""Host-local interpolation of measured split latency, with held-out validation.

This simulator interpolates complete measured serial/concurrent paths. It never
assumes sum/max of separately measured stages captures overlap. Predictions are
restricted to the same run, layout, thread count, block size, retrieval fraction,
CPU share, and timing scope, and never extrapolate beyond measured token counts.
"""
import argparse
import json
import math
from pathlib import Path
import statistics


KEY_FIELDS = ('operation', 'threads', 'block_size', 'retrieval_fraction', 'cpu_share',
              'heads', 'rank', 'shared_dim', 'nope_dim', 'value_dim', 'key_tile', 'storage_dtype', 'compute_dtype', 'layout', 'host_cache_pinned')


def interpolate(points, tokens):
    """Piecewise linear interpolation; fit data alone supplies the points."""
    points = sorted(points)
    if len(points) < 2 or len({x for x, _ in points}) != len(points):
        raise ValueError('Need at least two unique fit token counts')
    if not all(math.isfinite(float(y)) and y > 0 for _, y in points):
        raise ValueError('Timing observations must be finite and positive')
    if tokens < points[0][0] or tokens > points[-1][0]:
        raise ValueError('Extrapolation is not supported')
    for x, y in points:
        if x == tokens:
            return y
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 < tokens < x1:
            return y0 + (y1-y0)*(tokens-x0)/(x1-x0)
    raise ValueError('No interpolation bracket')


def summarize(rows, max_relative_error=.25):
    if not math.isfinite(max_relative_error) or max_relative_error <= 0:
        raise ValueError('Held-out error threshold must be finite and positive')
    if not rows or rows[0].get('event') != 'started' or rows[-1].get('event') != 'experiment_complete':
        raise ValueError('Only complete profile runs may calibrate a cost model')
    if rows[0]['environment']['device'] != 'cuda':
        return dict(status='cpu_only_no_split_calibration', environment=rows[0]['environment'],
                    reason='CPU-only timings cannot predict PCIe, GPU attention, or overlap')
    groups = {}
    for row in rows:
        if row.get('event') == 'measurement' and row.get('operation') in ('split_serial', 'split_concurrent', 'dispatch_serial'):
            key = tuple(row[k] for k in KEY_FIELDS)
            if not row.get('samples_ms') or any(not math.isfinite(x) or x <= 0 for x in row['samples_ms']):
                raise ValueError('Invalid raw timings')
            if not math.isclose(statistics.median(row['samples_ms']), row['median_ms'], rel_tol=1e-9):
                raise ValueError('Stored median disagrees with raw samples')
            groups.setdefault(key, []).append(row)
    validations, unavailable = [], []
    for key, records in groups.items():
        fit = [(r['selected_tokens'], r['median_ms']) for r in records if r['dataset'] == 'fit']
        for row in records:
            if row['dataset'] != 'holdout':
                continue
            context = dict(zip(KEY_FIELDS, key))
            context.update(context_tokens=row['context_tokens'], selected_tokens=row['selected_tokens'])
            try:
                predicted = interpolate(fit, row['selected_tokens'])
            except ValueError as error:
                unavailable.append(dict(**context, reason=str(error)))
                continue
            measured = row['median_ms']
            validations.append(dict(**context, predicted_ms=predicted, measured_ms=measured,
                                    relative_error=(predicted-measured)/measured,
                                    absolute_relative_error=abs(predicted-measured)/measured))
    comparisons = {}
    for record in validations:
        key = tuple(record[k] for k in KEY_FIELDS if k != 'cpu_share') + (record['context_tokens'],)
        comparisons.setdefault(key, []).append(record)
    recommendations = []
    for records in comparisons.values():
        baseline = next((r for r in records if r['cpu_share'] == 0), None)
        if baseline is None:
            continue
        picked = min(records, key=lambda r: (r['predicted_ms'], r['cpu_share']))
        measured_best = min(records, key=lambda r: (r['measured_ms'], r['cpu_share']))
        recommendations.append(dict(
            **{k: picked[k] for k in KEY_FIELDS if k != 'cpu_share'},
            context_tokens=picked['context_tokens'], predicted_cpu_share=picked['cpu_share'],
            measured_best_cpu_share=measured_best['cpu_share'],
            predicted_component_speedup=baseline['predicted_ms']/picked['predicted_ms'],
            measured_selected_speedup=baseline['measured_ms']/picked['measured_ms'],
            selected_regret=picked['measured_ms']/measured_best['measured_ms']-1))
    maximum_error = max((r['absolute_relative_error'] for r in validations), default=None)
    gate_pass = bool(validations) and not unavailable and maximum_error <= max_relative_error
    status = ('validated_for_benchmark' if gate_pass else
              'heldout_validation_failed' if validations else 'insufficient_bracketed_holdout_data')
    return dict(status=status,
                model='within-run piecewise linear interpolation of measured complete split paths',
                environment=rows[0]['environment'], source_sha256=rows[0].get('source_sha256'),
                validation_count=len(validations),
                validation_gate=dict(pass_=gate_pass,
                                     maximum_allowed_absolute_relative_error=max_relative_error,
                                     scope='all bracketed held-out split observations; no missing brackets allowed'),
                mean_absolute_relative_error=statistics.mean(r['absolute_relative_error'] for r in validations) if validations else None,
                max_absolute_relative_error=maximum_error,
                validations=validations, unavailable=unavailable,
                recommendations=recommendations if gate_pass else [],
                exploratory_candidates=[] if gate_pass else recommendations,
                limits=['synthetic one-layer attention path, not complete-model decode speed',
                        'split_serial/concurrent use prepacked subsets and exclude query absorption/final projection; predictions do not apply to dispatch_serial',
                        'dispatch_serial measures actual contiguous-run adapter including query absorption/final projection; selection and current KV append excluded',
                        'no quality/EOS prediction; no extrapolation to different hosts or shapes',
                        'recommendations are experimental; no default backend changes'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input')
    p.add_argument('--output')
    p.add_argument('--max-relative-error', type=float, default=.25,
                   help='Predeclared maximum held-out absolute relative error; default 0.25')
    args = p.parse_args()
    result = summarize([json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()],
                       args.max_relative_error)
    rendered = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        with Path(args.output).open('x') as handle:
            handle.write(rendered)
    else:
        print(rendered, end='')


if __name__ == '__main__':
    main()
