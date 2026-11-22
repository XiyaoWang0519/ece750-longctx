"""Validate complete paired rounds and plot archived true whole-model latency."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


CONTRASTS = (
    ('remove_position_preparation', 'old-0pct', 'range-only-0pct'),
    ('use_existing_gpu_math', 'range-only-0pct', 'new-0pct-4096'),
    ('full_zero_share_repair_4096', 'old-0pct', 'new-0pct-4096'),
    ('larger_gpu_tiles', 'new-0pct-4096', 'new-0pct-32768'),
    ('full_mixed_share_repair_4096', 'old-25pct', 'new-25pct-4096'),
    ('cpu_share_on_partial_loop_4096', 'range-only-0pct', 'new-25pct-4096'),
    ('cpu_share_on_fixed_runtime_4096', 'new-0pct-4096', 'new-25pct-4096'),
    ('cpu_share_on_fixed_runtime_32768', 'new-0pct-32768', 'new-25pct-32768'),
)
EXACT_PAIRS = {
    ('old-0pct', 'range-only-0pct'),
    ('old-25pct', 'new-25pct-4096'),
    ('existing-gpu-4096', 'new-0pct-4096'),
    ('existing-gpu-32768', 'new-0pct-32768'),
}
CROSS_SHARE_PAIRS = {
    ('new-0pct-4096', 'new-25pct-4096'),
    ('new-0pct-32768', 'new-25pct-32768'),
}


def aggregate(rows):
    metadata = rows[0]
    repeats = range(metadata['repeats'])
    if metadata['event'] != 'started' or rows[-1]['event'] != 'complete':
        raise ValueError('The benchmark did not complete')
    measurements = {}
    for row in rows:
        if row['event'] != 'measurement' or row['repeat'] < 0:
            continue
        key = row['case'], row['repeat']
        if key in measurements or len(row['samples']) != metadata['steps']:
            raise ValueError(f'Duplicate or incomplete path {key}')
        if row['context_tokens'] != 524288:
            raise ValueError('Unexpected context length')
        step_times = [s['ms'] for s in row['samples']]
        if not all(math.isfinite(t) and t > 0 for t in step_times):
            raise ValueError(f'Invalid step time for {key}')
        if not math.isclose(math.fsum(step_times), row['total_ms'], rel_tol=1e-12):
            raise ValueError(f'Step times do not sum to the recorded total for {key}')
        measurements[key] = row
    cases = [case['name'] for case in metadata['cases']]
    if set(measurements) != {(case, rep) for case in cases for rep in repeats}:
        raise ValueError('Missing paired rounds')
    summaries = {}
    for case in cases:
        records = [measurements[case, rep] for rep in repeats]
        if len({r['logits_sha256'] for r in records}) != 1:
            raise ValueError(f'Logits drift across repeats for {case}')
        times = [r['total_ms'] for r in records]
        summaries[case] = dict(median_ms=statistics.median(times), min_ms=min(times),
                               max_ms=max(times), repeat_totals_ms=times,
                               peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in records),
                               split_metrics=records[0]['split_metrics'])
    contrasts = []
    for name, reference, candidate in CONTRASTS:
        a, b = [summaries[k]['repeat_totals_ms'] for k in (reference, candidate)]
        changes = [100 * (1-y/x) for x, y in zip(a, b)]
        contrasts.append(dict(contrast=name, reference=reference, candidate=candidate,
                              median_paired_reduction_pct=statistics.median(changes),
                              min_paired_reduction_pct=min(changes),
                              max_paired_reduction_pct=max(changes)))
    numerical = [r for r in rows if r['event'] == 'numerical_comparison' and r['repeat'] >= 0]
    expected = {(a, b, rep) for a, b in EXACT_PAIRS | CROSS_SHARE_PAIRS for rep in repeats}
    observed = {(r['reference'], r['candidate'], r['repeat']) for r in numerical}
    if len(numerical) != len(expected) or observed != expected:
        raise ValueError('Incomplete or duplicate numerical comparisons')
    if any(not r['bit_equal'] for r in numerical if (r['reference'], r['candidate']) in EXACT_PAIRS):
        raise ValueError('Required exact comparison failed')
    return dict(context_tokens=524288, steps=metadata['steps'], repeats=metadata['repeats'],
                cases=summaries, contrasts=contrasts, numerical_comparisons=numerical)


def plot(summary, dest, chart_font=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    import numpy as np

    def label(english, chinese):
        return chinese if chart_font else english

    family = 'DejaVu Sans'
    if chart_font:
        fontManager.addfont(chart_font)
        family = FontProperties(fname=chart_font).get_name()
    steps, repeats = summary['steps'], summary['repeats']
    tasks = (
        ('old-0pct', label('Old code · GPU only', '旧代码 · GPU 全算')),
        ('range-only-0pct', label('Skip position prep · same GPU math', '只省掉整理 · GPU 全算')),
        ('new-0pct-4096', label('Fixed code · GPU only', '修复后 · GPU 全算')),
        ('new-25pct-4096', label('Fixed code · CPU does 25%', '修复后 · CPU 分担 25%')),
        ('new-0pct-32768', label('Fixed code · GPU only', '修复后 · GPU 全算')),
        ('new-25pct-32768', label('Fixed code · CPU does 25%', '修复后 · CPU 分担 25%')),
    )
    plt.rcParams.update({'font.family':family, 'pdf.fonttype':42, 'font.size':10})
    fig, ax = plt.subplots(figsize=(10, 4.9))
    fig.subplots_adjust(left=.36, right=.91, top=.76, bottom=.18)
    fig.text(.065,.93,label('What changed after removing redundant data preparation?',
                            '代码修完后，CPU 分担 25% 还划算吗？'),
             fontsize=16,fontweight='bold')
    fig.text(.065,.856,label(f'Kimi Linear 48B  /  512K context  /  same input and {steps} timed decode steps',
                             f'Kimi Linear 48B  /  同一份 512K 历史  /  计时 {steps} 个生成步骤'))
    y = np.array([0, 1, 2, 3, 4.6, 5.6])
    values = [summary['cases'][k]['median_ms']/1000 for k,_ in tasks]
    colors = ['#778596', '#7aa1b8', '#146875', '#cf7331', '#146875', '#cf7331']
    ax.barh(y, values, color=colors, height=.53, zorder=2)
    spread = np.linspace(-.14, .14, repeats)
    for pos, value, (key, _) in zip(y, values, tasks):
        points = [x/1000 for x in summary['cases'][key]['repeat_totals_ms']]
        ax.scatter(points, pos+spread, s=16, c='#0a3446', alpha=.83,
                   edgecolors='white', linewidths=.35, zorder=3)
        ax.text(max(max(points),value)+.12,pos,f'{value:.2f} s', va='center', fontsize=9)
    ax.axhline(3.8, color='#c6d2d8', linewidth=.8)
    ax.set_yticks(y, [name for _,name in tasks])
    ax.invert_yaxis()
    ax.set_xlim(0, max(values)*1.18)
    ax.set_xlabel(label('Total decode time (seconds, lower is faster)', '总耗时（秒，越短越快）'))
    ax.grid(axis='x', color='#e6ecef')
    ax.tick_params(axis='both', length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(-.02, .995, label('4,096 tokens per block', '每块最多 4,096 个 token'), transform=ax.transAxes,
            fontsize=8, color='#344554', va='bottom')
    ax.text(-.02, .281, label('32,768 tokens per block', '每块最多 32,768 个 token'), transform=ax.transAxes,
            fontsize=8, color='#344554', va='bottom')
    fig.text(.065,.05,label(f'Bars show medians. Dots show the {repeats} recorded repeats. '
                           'Each repeat includes CPU-to-GPU transfers but starts with the prefix ready.',
                           f'条形为中位数，圆点是 {repeats} 次实测。计时包含搬运和计算，从历史缓存就绪后开始。'),
             fontsize=8.5, color='#344554')
    fig.savefig(dest/'latency-comparison.png',dpi=200)
    fig.savefig(dest/'latency-comparison.pdf',metadata={'CreationDate':None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--chart-font', type=Path, help='Use this CJK font to label the chart in Chinese')
    args = parser.parse_args()
    with args.log.open() as file:
        summary = aggregate([json.loads(line) for line in file])
    args.output.mkdir(exist_ok=True)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    with (args.output/'paired-contrasts.csv').open('w', newline='') as file:
        contrasts = summary['contrasts']
        writer = csv.DictWriter(file, fieldnames=contrasts[0])
        writer.writeheader()
        writer.writerows(contrasts)
    if args.plot:
        plot(summary, args.output, chart_font=args.chart_font)


if __name__ == '__main__':
    main()
