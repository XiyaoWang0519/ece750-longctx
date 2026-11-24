"""Draw the two-ended simulator figures from the archived sweep tables."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
RUN = HERE/'run'
INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
LINE = '#256abf'
DIVERGING = LinearSegmentedColormap.from_list(
    'faster_slower', ['#104281', '#2a78d6', '#86b6ef', '#f0efec', '#ec9288', '#d95c50', '#8a2620'])
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'figure.facecolor': SURFACE,
                     'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
                     'pdf.fonttype': 42})


def rows(name):
    with (RUN/name).open(newline='') as file:
        return list(csv.DictReader(file))


def save(figure, name):
    for suffix in ('png', 'pdf'):
        figure.savefig(HERE/f'{name}.{suffix}', dpi=180, bbox_inches='tight',
                       metadata={'CreationDate': None} if suffix == 'pdf' else None)


def sensitivity():
    table = rows('sensitivity.csv')
    speeds = sorted({float(r['cpu_speed']) for r in table})
    overheads = sorted({float(r['overhead_ms']) for r in table})
    norm = Normalize(-20, 20)
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True, constrained_layout=True)
    for axis, (context, title) in zip(axes, ((524288, '512K context'), (1048544, '1M context'))):
        values = {(float(r['cpu_speed']), float(r['overhead_ms'])): float(r['change_pct'])
                  for r in table if int(r['context_tokens']) == context}
        grid = [[values[s, o] for o in overheads] for s in speeds]
        axis.imshow(grid, cmap=DIVERGING, norm=norm, origin='lower', aspect='auto')
        for y, speed in enumerate(speeds):
            for x, overhead in enumerate(overheads):
                value = values[speed, overhead]
                axis.text(x, y, f'{value:+.1f}%', ha='center', va='center', fontsize=9,
                          color='white' if abs(value) >= 9 else INK)
        axis.add_patch(Rectangle((overheads.index(.52) - .5, speeds.index(1.) - .5), 1, 1,
                                 fill=False, edgecolor=INK, linewidth=1.6))
        axis.set_xticks(range(len(overheads)), [f'{o:g}' for o in overheads])
        axis.set_yticks(range(len(speeds)), [f'{s:g}x' for s in speeds])
        axis.set_xlabel('Fixed overhead per MLA layer (ms)')
        axis.set_title(title, loc='left', fontsize=11, color=INK)
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel('CPU speed relative to archived kernel')
    figure.suptitle('Predicted decode time change vs GPU-only (blue = faster, red = slower; '
                    'outlined = central estimate)', x=0.01, ha='left', fontsize=11, color=INK)
    save(figure, 'sensitivity')
    plt.close(figure)


def by_length():
    table = rows('by-length.csv')
    summary = json.loads((RUN/'summary.json').read_text())
    x = [int(r['context_tokens'])/1000 for r in table]
    y = [float(r['change_pct']) for r in table]
    figure, axis = plt.subplots(figsize=(7.4, 3.9), constrained_layout=True)
    axis.axhline(0, color=MUTED, linewidth=1)
    axis.plot(x, y, color=LINE, linewidth=2)
    axis.grid(axis='y', color=GRID, linewidth=.8)
    axis.set_axisbelow(True)
    for spine in ('top', 'right', 'left'):
        axis.spines[spine].set_visible(False)
    axis.spines['bottom'].set_color(GRID)
    axis.tick_params(length=0)
    axis.set_xlabel('Context length (thousand tokens)')
    axis.set_ylabel('Time change vs GPU-only (%)')
    axis.set_title('Predicted two-ended decode time by context length', loc='left', fontsize=11, color=INK)
    point = summary['central_break_even_context']/1000
    axis.axvline(point, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    axis.annotate(f'Faster from about {point:.0f}K', (point, 6), xytext=(point + 18, 6),
                  color=MUTED, va='center')
    for row in summary['central']:
        if row['context_tokens'] in (524288, 1048544):
            px, py = row['context_tokens']/1000, row['change_pct']
            axis.plot([px], [py], 'o', markersize=8, color=LINE, markeredgecolor=SURFACE, markeredgewidth=2)
            offset = (0, -18) if row['context_tokens'] == 524288 else (-6, 10)
            axis.annotate(f"{py:+.1f}%", (px, py), xytext=offset, textcoords='offset points',
                          ha='center' if offset[0] == 0 else 'right', color=INK)
    save(figure, 'by-length')
    plt.close(figure)


if __name__ == '__main__':
    sensitivity()
    by_length()
