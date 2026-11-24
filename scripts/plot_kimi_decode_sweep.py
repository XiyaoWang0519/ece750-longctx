"""Render the archived Kimi split sweep as publication-quality static figures."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter
import numpy as np


def load_grid(path):
    with path.open(newline='') as file:
        rows = list(csv.DictReader(file))
    contexts = sorted({int(row['context_tokens']) for row in rows})
    threads = sorted({int(row['threads']) for row in rows})
    grid = {(float(row['fraction']), int(row['threads']), int(row['context_tokens'])): row for row in rows}
    if len(rows) != len(grid) or len(grid) != 2 * len(threads) * len(contexts):
        raise ValueError('Incomplete or duplicate figure grid')
    return grid, contexts, threads


def draw_panel(ax, grid, contexts, threads, fraction, field, color_map, norm, digits):
    values = np.asarray([[float(grid[fraction, t, n][field]) for n in contexts] for t in threads])
    cells = ax.imshow(values, cmap=color_map, norm=norm, aspect='auto', interpolation='nearest')
    labels = [('~1M' if n > 1_000_000 else f'{n // 1024}K') for n in contexts]
    ax.set_xticks(range(len(contexts)), labels)
    ax.set_yticks(range(len(threads)), threads)
    ax.set_xticks(np.arange(len(contexts) + .5) - .5, minor=True)
    ax.set_yticks(np.arange(len(threads) + .5) - .5, minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='both', length=0, pad=6)
    ax.set_xlabel('Context tokens')
    ax.set_ylabel('CPU threads')
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        r, g, b, _ = cells.cmap(cells.norm(value))
        luminance = sum(w * (v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4)
                        for w, v in zip((.2126, .7152, .0722), (r, g, b)))
        text_color = '#ffffff' if luminance < .179 else '#14212c'
        ax.text(col, row, f'{value:.{digits}%}', color=text_color, ha='center', va='center',
                fontsize=9)
    return cells


def render(grid, contexts, threads, out):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'font.size': 10, 'text.color': '#14212c',
                         'axes.labelcolor': '#344554', 'xtick.color': '#344554',
                         'ytick.color': '#344554', 'savefig.facecolor': 'white'})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.15), sharey=True)
    fig.subplots_adjust(left=.074, right=.906, top=.76, bottom=.25, wspace=.24)
    fig.text(.074, .94, 'Which CPU attention share does the simulator choose?',
             fontsize=17, fontweight='bold')
    fig.text(.074, .866, 'Kimi Linear 48B  /  batch 1  /  16 teacher-forced decode steps',
             color='#344554')
    for ax, fraction, title in zip(axes, (1., .1), ('Full history', 'Fine10')):
        image = draw_panel(ax, grid, contexts, threads, fraction, 'winner_cpu_share',
                           'GnBu', Normalize(0, 1), 0)
        ax.set_title(title, loc='left', fontweight='bold', pad=10)
    fig.colorbar(image, cax=fig.add_axes([.926, .25, .014, .51]),
                 format=PercentFormatter(xmax=1), ticks=[0, .5, 1])
    fig.text(.074, .077, 'Fastest predicted split among candidates available for each cell. '
             'Candidate sets are smaller at 8 and 12 threads.', fontsize=8.5, color='#344554')
    save(fig, out, 'winning-cpu-share')

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.9))
    fig.subplots_adjust(left=.074, right=.906, top=.83, bottom=.13, hspace=.58, wspace=.24)
    fig.text(.074, .955, 'How much decode time does the chosen split save?',
             fontsize=17, fontweight='bold')
    fig.text(.074, .915, 'Predicted reduction relative to the best configuration at each endpoint',
             color='#344554')
    for row, (field, label) in enumerate((('cpu0', '0% CPU'), ('cpu100', '100% CPU'))):
        for col, (fraction, retrieval) in enumerate(((1., 'Full history'), (.1, 'Fine10'))):
            ax = axes[row, col]
            image = draw_panel(ax, grid, contexts, threads, fraction,
                               f'predicted_reduction_vs_{field}', 'Blues', Normalize(0, 1), 0)
            ax.set_title(f'{retrieval} · vs {label}', loc='left', fontweight='bold', pad=10)
    fig.colorbar(image, cax=fig.add_axes([.926, .13, .014, .70]),
                 format=PercentFormatter(xmax=1), ticks=[0, .25, .5, .75, 1])
    fig.text(.074, .063, '0% savings means the chosen configuration ties the endpoint. '
             'These are predicted decode costs on registered training traces.', fontsize=8.5, color='#344554')
    save(fig, out, 'endpoint-latency-reduction')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, top=.73, bottom=.23, wspace=.16)
    fig.text(.075, .94, 'The best split still trails the existing decode paths',
             fontsize=17, fontweight='bold')
    fig.text(.075, .87, 'Same trace, retrieval budget and thread count in each comparison',
             color='#344554')
    x = np.arange(len(contexts))
    labels = ['~1M' if n > 1_000_000 else f'{n // 1024}K' for n in contexts]
    for ax, fraction, ref in zip(axes, (1., .1), ('Full history vs absorbed', 'Fine10 vs selected')):
        predicted, measured = [np.asarray([
            [float(grid[fraction, t, n][f'winner_{source}_ms']) /
             float(grid[fraction, t, n][f'reference_{source}_ms']) for t in threads]
            for n in contexts]) for source in ('predicted', 'training')]
        ax.axhline(1, color='#617481', linewidth=1.1, zorder=1)
        ax.scatter((x[:, None] + np.linspace(-.09, .09, len(threads))).ravel(), measured.ravel(),
                   s=24, color='#087f8c', alpha=.65, linewidths=0,
                   label='Measured · one point per thread count', zorder=3)
        ax.plot(x, np.median(predicted, axis=1), color='#083e6b', marker='D', markersize=4,
                linewidth=1.6, linestyle='--', label='Predicted · median across threads', zorder=4)
        ax.set_title(ref, loc='left', fontweight='bold', pad=10)
        ax.set_xticks(x, labels)
        ax.set_xlabel('Context tokens')
        ax.set_yticks([1, 2, 4, 6, 8], ['1×', '2×', '4×', '6×', '8×'])
        ax.set_ylim(.8, 8.65)
        ax.grid(axis='y', color='#e6ecef', linewidth=.8, zorder=0)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel('Split time / reference time')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.075, .84), ncol=2, frameon=False,
               borderaxespad=0, fontsize=9)
    fig.text(.075, .066, '1× means equal latency. Measured points use the median across six archived '
             'training repeats per configuration.', fontsize=8.5, color='#344554')
    save(fig, out, 'split-vs-existing-backend')


def save(fig, out, name):
    fig.savefig(out/f'{name}.png', dpi=200)
    fig.savefig(out/f'{name}.pdf', metadata={'CreationDate': None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    grid, contexts, threads = load_grid(args.grid)
    args.output.mkdir()
    render(grid, contexts, threads, args.output)
    (args.output/'plot-versions.json').write_text(json.dumps(
        {'matplotlib': matplotlib.__version__, 'numpy': np.__version__}, indent=2)+'\n')


if __name__ == '__main__':
    main()
