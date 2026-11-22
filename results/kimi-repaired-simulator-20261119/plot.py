"""Show simulated and observed CPU-share gains against the fastest GPU path."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import PercentFormatter


def load(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def render(predicted, calibration, validation, output, font):
    fontManager.addfont(font)
    plt.rcParams.update({'font.family': FontProperties(fname=font).get_name(),
                         'pdf.fonttype': 42, 'axes.unicode_minus': False, 'font.size': 10})
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.75))
    fig.subplots_adjust(left=.085, right=.974, bottom=.244, top=.735, wspace=.29)
    fig.text(.085, .95, '让 CPU 帮算，什么时候比 GPU 全算快？', fontsize=18, weight='bold')
    fig.text(.085, .874, 'Kimi 48B · 百分比以同一检索比例下最快的 GPU 全算为基准 · 正数代表省时',
             color='#354656', fontsize=10)
    palette = ('#317383', '#9a5c25', '#183a58')
    for ax, fraction in zip(axes, (1., .1)):
        def points(rows):
            subset = [r for r in rows if float(r['fraction']) == fraction]
            return ([int(r['n'])/1024 for r in subset], [float(r['cpu_gain_pct']) for r in subset])
        ax.axhline(0, color='#687680', lw=1.0, zorder=1)
        short = [r for r in predicted if int(r['n'])<=131072]
        ax.plot(*points(short), color=palette[0], lw=1.6, label='Simulator 预测')
        long = [r for r in predicted if int(r['n'])>131072]
        if fraction == 1.:
            ax.plot(*points(long), color=palette[0], lw=1.6, ls='--', label='只覆盖 25% CPU 的预测')
        ax.scatter(*points(calibration), s=39, color=palette[2], edgecolor='white', lw=.5,
                   zorder=4, label='用来校准的实测')
        if validation:
            ax.scatter(*points(validation), s=61, marker='D', color=palette[1], edgecolor='white',
                       lw=.6, zorder=5, label='新输入上的实测')
        ax.set_title('查看全部历史' if fraction == 1. else '查看约 10% 的历史',
                     loc='left', weight='bold', fontsize=13)
        ax.set_xticks([32,128,256,384,512] if fraction==1. else [32,64,96,128])
        ax.set_xlabel('历史长度（K token）')
        ax.set_ylabel('CPU 帮算省下的耗时')
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.grid(axis='y', color='#e6edf0', zorder=0)
        ax.tick_params(length=0, pad=5)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo,-4), max(hi,4))
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.08,.828),
               ncol=4, frameon=False, fontsize=8.5, borderaxespad=0)
    fig.text(.085,.055,'实测点来自六轮配对、每轮 16 步，包含数据搬运和计算。图的范围随各配置的校准点而定。',
             fontsize=8.5,color='#354656')
    fig.savefig(output.with_suffix('.png'), dpi=200)
    fig.savefig(output.with_suffix('.pdf'), metadata={'CreationDate': None})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('sweep','calibration','output','font'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--validation', type=Path)
    a=parser.parse_args()
    render(load(a.sweep),load(a.calibration),load(a.validation) if a.validation else [],a.output,a.font)
