"""Compare fixed split/prefetch choices on a registered TRAINING trajectory.

No fitting or remote work. Measured training totals are a separate descriptive
cross-check, never inputs to simulator predictions or independent certification.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.kimi_workload_simulator import TrainingModels, replay


def compare(bundle, trace, workload, steps):
    models = TrainingModels(bundle)
    rows = models.training_rows(trace, 'decode')
    configs = {}
    for row in rows:
        if row['event'] == 'trajectory' and row['workload'] == workload:
            c = row['config']
            if c['backend'] == 'split' and c['fraction'] == 1.:
                if c['name'] in configs and c != configs[c['name']]:
                    raise ValueError('Ambiguous configuration name')
                configs[c['name']] = c
    expected = {(s, e, p) for s in (0., .25, .5, .75, 1.)
                for e in ('serial', 'concurrent') for p in (False, True)}
    actual = {(c['share'], c['execution'], c['prefetch']) for c in configs.values()}
    if actual != expected or len(configs) != 20:
        raise ValueError('This comparison requires the complete 5 x 2 x 2 training matrix')
    results = []
    # Predictions are fully produced before reading any measured latency fields.
    for c in sorted(configs.values(), key=lambda c: (c['share'], c['execution'], c['prefetch'])):
        plan = models.prepare(dict(id='comparison', arrival_ms=0,
            initialization=dict(mode='prepared_prefix'),
            decode=dict(trace=trace, workload=workload, config_name=c['name'], steps=steps)))
        simulated = replay([plan])
        results.append(dict(config=c, predicted_total_ms=simulated['requests'][0]['service_ms'],
                            predicted_mean_step_ms=simulated['requests'][0]['service_ms']/steps))
    for result in results:
        repeats = [r for r in rows if r['event'] == 'trajectory' and r['workload'] == workload
                   and r['config'] == result['config']]
        if len(repeats) != rows[0]['args']['repeats'] or len({r['repeat'] for r in repeats}) != len(repeats):
            raise ValueError('Incomplete/duplicate training repeats')
        if any(len(r['samples']) < steps for r in repeats):
            raise ValueError('Missing measured steps')
        totals = [sum(s['ms'] for s in r['samples'][:steps]) for r in repeats]
        observed = statistics.median(totals)
        result.update(measured_training_total_median_ms=observed, measured_repeat_totals_ms=totals,
                      relative_error=result['predicted_total_ms']/observed-1)
    baseline = next(r for r in results if (r['config']['share'], r['config']['execution'], r['config']['prefetch']) == (0., 'serial', False))
    for r in results:
        r['predicted_speedup_vs_gpu_attention_serial_no_prefetch'] = baseline['predicted_total_ms']/r['predicted_total_ms']
        r['measured_training_speedup_vs_same_baseline'] = baseline['measured_training_total_median_ms']/r['measured_training_total_median_ms']
    predicted_best = min(results, key=lambda r: r['predicted_total_ms'])
    measured_best = min(results, key=lambda r: r['measured_training_total_median_ms'])
    # Check the sealed models again after the descriptive comparison: no refit.
    TrainingModels(bundle)
    return dict(status='training_only_descriptive_comparison_not_independent_validation',
        recommendations_enabled=False, workload=workload, trace=trace, steps=steps,
        threads=rows[0]['args']['threads'], repeats=rows[0]['args']['repeats'],
        initialization='prepared_prefix', fraction=1.0, backend='split',
        cost_basis='sum of per-step predicted p50; measured column is median repeated trajectory sum',
        models=models.seals, training_inputs=models.inputs,
        simulator_sha256=hashlib.sha256((ROOT/'analysis/kimi_workload_simulator.py').read_bytes()).hexdigest(),
        comparison_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        predicted_fastest=predicted_best['config']['name'], measured_training_fastest=measured_best['config']['name'],
        predicted_choice_training_slowdown_vs_best=predicted_best['measured_training_total_median_ms']/measured_best['measured_training_total_median_ms']-1,
        maximum_absolute_training_error=max(abs(r['relative_error']) for r in results),
        results=results)


def markdown(report):
    rows = report['results']
    columns = [('serial', False), ('serial', True), ('concurrent', False), ('concurrent', True)]
    out = [f"# {report['workload']} 训练轨迹分工/预取对比", '',
           f"固定：split backend、全量选块、{report['threads']}线程、{report['steps']}步、batch=1、已准备prefix。",
           '每种方案从相同起点独立模拟，不把不同方案排在同一队列里比较响应时间。', '',
           '**每格：预测 / 训练实测中位总耗时（毫秒），越低越好。**', '',
           '| CPU attention份额 | 串行/无预取 | 串行/预取 | 并发/无预取 | 并发/预取 |',
           '|---|---:|---:|---:|---:|']
    for share in (0., .25, .5, .75, 1.):
        cells = []
        for execution, prefetch in columns:
            r = next(r for r in rows if (r['config']['share'],r['config']['execution'],r['config']['prefetch']) == (share, execution, prefetch))
            cells.append(f"{r['predicted_total_ms']:.1f} / {r['measured_training_total_median_ms']:.1f}")
        out.append(f"| {share:.0%} | " + ' | '.join(cells) + ' |')
    out += ['', f"预测最快：`{report['predicted_fastest']}`。训练实测最快：`{report['measured_training_fastest']}`。",
            f"预测选择在该训练集上相对实测最快的耗时差：{report['predicted_choice_training_slowdown_vs_best']:.2%}。",
            f"20组最大训练内总耗时预测误差：{report['maximum_absolute_training_error']:.2%}。", '',
            '这些数据参与过拟合，因此误差和排序一致性不是独立泛化证据，也不据此修改参数或开启自动推荐。',
            'CPU份额仅指所选KV的attention分工；权重/KDA仍在GPU，0% CPU也不是全部KV常驻GPU的baseline。',
            'prefetch指跨层KV预取。100% CPU时GPU attention分区为空，预取通常没有可重叠的KV工作。',
            '不含prefill、索引上传、模型加载或prefix恢复；没有在服务器新增任何测量。', '']
    return '\n'.join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--trace', required=True)
    p.add_argument('--workload', required=True)
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    if a.output_dir.exists():p.error('Use a new output directory; do not overwrite evidence')
    result = compare(json.loads(a.bundle.read_text()), a.trace, a.workload, a.steps)
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (a.output_dir/'comparison.md').write_text(markdown(result))
    with (a.output_dir/'comparison.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['cpu_share','execution','prefetch','predicted_total_ms','measured_training_total_median_ms','relative_error'])
        for r in result['results']:
            c=r['config'];writer.writerow([c['share'],c['execution'],c['prefetch'],r['predicted_total_ms'],r['measured_training_total_median_ms'],r['relative_error']])
    print(markdown(result))


if __name__ == '__main__':main()
