"""Read-only partial independent decode report. Never fits or certifies a model.

Uses the original frozen per-path/decision metrics and thresholds. Missing paths
stay missing; decisions are reported only for complete candidate groups.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from analysis import kimi_expanded_simulator as frozen
from analysis.kimi_concurrent_simulator import prediction, hardware_signature
from analysis.kimi_sim_predict import read, quantile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path_metrics(pp, totals):
    xs = [v for p in pp for v in p['samples']]
    actual = statistics.median(xs)
    pred = statistics.median(p['prediction'][0] for p in pp)
    tail = quantile(xs, .95)
    predicted_tail = statistics.median(p['prediction'][1] for p in pp)
    actual_total = statistics.median(totals)
    predicted_total = sum(p['prediction'][0] for p in pp)
    r = dict(measured_p50=actual, predicted_p50=pred,
             measured_p95=tail, predicted_p95=predicted_tail,
             measured_total_ms=actual_total, predicted_total_ms=predicted_total,
             p50_error=abs(pred/actual-1), p95_error=abs(predicted_tail/tail-1),
             total_error=abs(predicted_total/actual_total-1),
             signed_total_error=predicted_total/actual_total-1,
             step_pass_fraction=sum(abs(p['prediction'][0]/p['p50']-1)<=.15 for p in pp)/len(pp))
    r['passed'] = r['p50_error']<=.1 and r['p95_error']<=.2 and r['total_error']<=.1 and r['step_pass_fraction']>=.9
    r['failed_gates'] = [k for k, yes in [('p50',r['p50_error']<=.1), ('p95',r['p95_error']<=.2),
                                        ('total',r['total_error']<=.1), ('steps',r['step_pass_fraction']>=.9)] if not yes]
    return r


def coverage_and_decisions(summaries, plan):
    expected = {(w, int(t), c['name']): c for w in plan['workloads']
                for t, configs in plan['configs_by_threads'].items() for c in configs}
    actual = {}
    for r in summaries:
        key = r['workload'], r['threads'], r['config']['name']
        require(key not in actual, f'Duplicate independent path: {key}')
        require(key in expected and r['config']==expected[key], f'Unknown/config-changed path: {key}')
        require(r['n']==plan['workloads'][r['workload']], 'Unexpected workload length')
        actual[key] = r
    decisions = []
    groups = {(w,c['fraction']) for (w,t,name),c in expected.items()}
    for w,fraction in sorted(groups):
        keys = {k for k,c in expected.items() if k[0]==w and c['fraction']==fraction}
        present = keys & actual.keys()
        if present != keys:
            decisions.append(dict(workload=w, fraction=fraction, status='pending_incomplete_candidates',
                                  available=len(present), expected=len(keys)))
            continue
        # Same stable path order/tie behavior as the original evaluator.
        group = [r for r in summaries if r['workload']==w and r['config']['fraction']==fraction]
        chosen = min(group, key=lambda r:r['predicted_p50'])
        best = min(group, key=lambda r:r['measured_p50'])
        regret = chosen['measured_p50']/best['measured_p50']-1
        decisions.append(dict(workload=w, n=chosen['n'], fraction=fraction, status='evaluated',
                              available=len(keys), expected=len(keys),
                              chosen=dict(threads=chosen['threads'], config=chosen['config']),
                              best=dict(threads=best['threads'], config=best['config']),
                              regret=regret, passed=regret<=.05))
    return dict(available_paths=len(actual), expected_paths=len(expected),
                missing_paths=[list(k) for k in sorted(expected.keys()-actual.keys())]), decisions


def aggregate(paths):
    return dict(paths=len(paths), passed=sum(r['passed'] for r in paths),
                failed=sum(not r['passed'] for r in paths),
                p50_error_median=statistics.median(r['p50_error'] for r in paths),
                p50_error_max=max(r['p50_error'] for r in paths),
                p95_error_max=max(r['p95_error'] for r in paths),
                total_error_median=statistics.median(r['total_error'] for r in paths),
                total_error_p95=quantile([r['total_error'] for r in paths], .95),
                total_error_max=max(r['total_error'] for r in paths),
                minimum_step_pass_fraction=min(r['step_pass_fraction'] for r in paths))


def report(state_path, predictor_path, freeze_path):
    predictor_bytes = predictor_path.read_bytes()
    predictor_sha = hashlib.sha256(predictor_bytes).hexdigest()
    model = json.loads(predictor_bytes)
    seal = json.loads(freeze_path.read_text())
    require(predictor_sha==seal['predictors']['decode']['sha256'], 'Predictor differs from original freeze')
    require(model['validation_plan']==seal['predictors']['decode']['validation_plan'], 'Frozen matrix differs')
    require(seal['latest_training_finished']<seal['frozen_at'], 'Training chronology failed')
    require(model['source_sha256']=={n:frozen.sha(Path(n)) for n in frozen.SOURCES}, 'Frozen prediction source changed')
    state = json.loads(state_path.read_text())
    inputs = [r for r in state['audited_runs'] if r.get('dataset')=='holdout' and r.get('passed')]
    require(inputs, 'No audited independent inputs')
    summaries, evidence = [], []
    training_hashes = {r['sha256'] for r in model['training']}
    for audit in inputs:
        folder = Path(audit['folder'])
        path = folder/'measure.jsonl'
        require(path.exists(), f'Missing local measurement: {path}')
        data_sha = frozen.sha(path)
        require(data_sha==audit['data_sha256'] and data_sha not in training_hashes, 'Audit SHA/training separation failed')
        require((folder/'status').read_text().strip()=='COMPLETE', f'Incomplete run: {folder}')
        archive = json.loads((folder/'archive.sha256.json').read_text())
        require(archive['measure.jsonl']==data_sha, 'Archive measurement SHA differs')
        rows = read(path); start = rows[0]
        require(start['args']['dataset']=='holdout' and start['predictor_sha256']==predictor_sha, 'Independent/predictor identity failed')
        require(seal['frozen_at']<start['time']<=rows[-1]['time'], 'Measurement predates freeze')
        require(frozen.sha(folder/'bench/kimi_expanded_measure.py')==model['benchmark_sha256'], 'Benchmark changed')
        require(frozen.fingerprint(path)==model['kernel_sha256'] and hardware_signature(path)==model['hardware'], 'Kernel/hardware changed')
        require(frozen.runtime_signature(start)==model['runtime_by_threads'][str(start['args']['threads'])], 'Runtime changed')
        require(start['args']['steps']==model['validation_plan']['steps'] and start['args']['repeats']==model['validation_plan']['repeats'], 'Repeats/steps differ')
        totals, repeats, groups = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in rows:
            if r['event']!='trajectory':continue
            key = r['workload'], r['n'], r['config']['name']
            xs = [s['ms'] for s in r['samples']]
            require(len(xs)==start['args']['steps'] and all(math.isfinite(x) and x>0 for x in xs), 'Invalid timings')
            require(abs(sum(xs)-r['total_ms'])<1e-8, 'Total differs from step sum')
            totals[key].append(r['total_ms']);repeats[key].append(r['repeat'])
        require(all(sorted(v)==list(range(start['args']['repeats'])) for v in repeats.values()), 'Missing/duplicate repeats')
        for p in frozen.points(rows):
            p=dict(p,prediction=prediction(model['models'][p['family']],p))
            groups[p['workload'],p['n'],p['config']['name']].append(p)
        require(len(groups)==audit['measured_paths'], 'Path count differs from raw audit')
        for (w,n,name), pp in groups.items():
            require(sorted(p['step'] for p in pp)==list(range(start['args']['steps'])), 'Missing/duplicate steps')
            r=dict(workload=w,n=n,threads=pp[0]['threads'],config=pp[0]['config'],source=str(path),
                   **path_metrics(pp, totals[w,n,name]))
            summaries.append(r)
        evidence.append(dict(path=str(path), sha256=data_sha, archive_sha256=frozen.sha(folder/'archive.sha256.json'),
                             raw_numeric_audit='previously_passed_in_work_state_not_rerun', paths=len(groups)))
    coverage,decisions=coverage_and_decisions(summaries,model['validation_plan'])
    require(predictor_path.read_bytes()==predictor_bytes, 'Predictor modified during report')
    by_length={str(n):aggregate([r for r in summaries if r['n']==n]) for n in sorted({r['n'] for r in summaries})}
    return dict(status='partial_independent_report_not_final_certification', independent_validation_passed=False,
                recommendations_enabled=False, predictor_sha256=predictor_sha,
                freeze_sha256=frozen.sha(freeze_path), report_source_sha256=frozen.sha(Path(__file__)),
                metric_source_sha256=model['source_sha256'], thresholds=dict(p50=.1,p95=.2,total=.1,step_error=.15,step_fraction=.9,regret=.05),
                scope='Frozen per-path decode costs and complete-group decisions; not workload queueing/prefill/end-to-end certification',
                coverage=coverage, overall=aggregate(summaries), by_length=by_length,
                paths=summaries, decisions=decisions, inputs=evidence,
                failure_count=sum(not r['passed'] for r in summaries),
                limitation='Only locally synchronized audited runs included; remote-only completed runs deferred during GPU timing. Original final evaluator unchanged.')


def markdown(r):
    a=r['overall'];c=r['coverage']
    lines=['# Interim independent decode evaluation','',
           f"This snapshot covers {c['available_paths']}/{c['expected_paths']} frozen paths from {len(r['inputs'])} locally verified run directories.",
           f"Under the original per-path criteria, {a['passed']} paths passed and {a['failed']} failed. Overall independent certification was still false at this checkpoint.",'',
           '| Context length | Paths | Passed/failed | p50 error, median/max | Total-time error, median/max | Max p95 error |',
           '|---|---:|---:|---:|---:|---:|']
    for n,x in r['by_length'].items():
        lines.append(f"| {n} | {x['paths']} | {x['passed']}/{x['failed']} | {x['p50_error_median']:.2%} / {x['p50_error_max']:.2%} | {x['total_error_median']:.2%} / {x['total_error_max']:.2%} | {x['p95_error_max']:.2%} |")
    lines+=['','## Configuration selection by candidate group','']
    for d in r['decisions']:
        if d['status']=='evaluated':
            lines.append(f"- {d['workload']} fraction={d['fraction']}: regret={d['regret']:.2%}, passed={d['passed']}; predicted t{d['chosen']['threads']} {d['chosen']['config']['name']}, measured best t{d['best']['threads']} {d['best']['config']['name']}")
        else:lines.append(f"- {d['workload']} fraction={d['fraction']}: {d['available']}/{d['expected']} candidates available. Regret relative to the best of the full group is undefined.")
    lines+=['','## Ten paths with the largest total-time errors','']
    for p in sorted(r['paths'],key=lambda p:p['total_error'],reverse=True)[:10]:
        lines.append(f"- {p['workload']} t{p['threads']} {p['config']['name']}: predicted={p['predicted_total_ms']:.1f}ms, actual={p['measured_total_ms']:.1f}ms, error={p['total_error']:.2%}, failed_gates={p['failed_gates']}")
    lines+=['','The JSON preserves all paths and failures. This interim comparison used the original full-matrix evaluation code, predictor and thresholds. No holdout observations entered fitting, coefficient selection or cost-model development.',
            'Checks covered the frozen model, source, hardware, runtime, freeze timing, previously audited data hashes, repeat counts, coverage and duplicate configurations. The logits check used the existing numerical audit of the original tensors.',
            'Large remote logs were transferred outside GPU timing windows. The coverage denominator includes outstanding groups and completed groups whose data had yet to arrive.',
            'FIFO request scheduling, combined prefill paths and end-to-end time to first token require separate validation.','']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,required=True);p.add_argument('--predictor',type=Path,required=True)
    p.add_argument('--freeze',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();require(not a.output_dir.exists(),'Use a fresh report directory')
    r=report(a.state,a.predictor,a.freeze)
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    (a.output_dir/'report.md').write_text(markdown(r))
    print(markdown(r))

if __name__=='__main__':main()
