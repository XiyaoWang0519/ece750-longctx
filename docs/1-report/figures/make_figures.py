"""Draw the two summary figures used in the README and in team messages.

Run from the repository root (matplotlib is not in requirements.txt):

    uv run --with matplotlib python docs/1-report/figures/make_figures.py

Writes decode-methods.png and final-matrix.png (English) and the same two
files with a -zh suffix (Chinese) next to this script.

The timings are the medians from the final matrix repeated on an idle server, job 82f62bc9
(results/kimi-final-matrix-r2-20261124). The method figure is a schematic: the
CPU segment is drawn at about its measured share of the full history, and
the fine10 block positions are illustrative.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
METHOD_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
GPU, CPU, SKIP = "#3d3d3a", "#6250d6", "#e4e3df"

TEXT = {
    "en": {
        "fonts": ["Helvetica Neue", "Helvetica", "Arial"],
        "methods": ["GPU only", "Fine10 retrieval", "CPU/GPU split", "Fine10 + CPU/GPU split"],
        "ylabel": "decode time (ms)",
        "legend": ["GPU", "CPU", "not selected"],
        "position": "token position",
        "suffix": "",
    },
    "zh": {
        "fonts": ["PingFang SC", "Hiragino Sans GB", "Heiti SC", "STHeiti"],
        "methods": ["纯 GPU", "fine10 检索", "CPU/GPU 切分", "fine10 + CPU/GPU 切分"],
        "ylabel": "decode 时间 (ms)",
        "legend": ["GPU", "CPU", "未选中"],
        "position": "token 位置",
        "suffix": "-zh",
    },
}

# Median total of 16 decode steps in ms, and the median paired change against GPU-only.
TIMINGS = {
    "512K": [(1737.1, None), (1169.5, "-32.7%"), (1559.8, "-10.3%"), (1075.4, "-38.1%")],
    "1M": [(2910.0, None), (1783.7, "-38.7%"), (2503.6, "-14.0%"), (1582.6, "-45.6%")],
}


def use_font(names):
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = [n for n in names if n in installed][:1] + ["DejaVu Sans"]
    plt.rcParams["font.family"] = family
    plt.rcParams["axes.unicode_minus"] = False


def final_matrix(text):
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    width, gap = 0.2, 0.012
    for g, values in enumerate(TIMINGS.values()):
        for i, (ms, change) in enumerate(values):
            x = g + (i - 1.5) * width
            ax.bar(x, ms, width=width - gap, color=METHOD_COLORS[i],
                   label=text["methods"][i] if g == 0 else None, zorder=3)
            if change:
                ax.text(x, ms + 45, change, ha="center", va="bottom", fontsize=15,
                        fontweight="bold", color=INK, zorder=4)
    ax.set_xticks([0, 1], list(TIMINGS), fontsize=16, color=INK)
    ax.set_ylim(0, 3500)
    ticks = range(0, 3001, 1000)
    ax.set_yticks(ticks, [f"{v:,}" for v in ticks], fontsize=12, color=INK2)
    ax.set_ylabel(text["ylabel"], fontsize=13, color=INK2, labelpad=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.set_xlim(-0.55, 1.55)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=4, frameon=False, fontsize=12.5,
              handlelength=1.0, handleheight=1.0, columnspacing=1.6, handletextpad=0.5, labelcolor=INK)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.09)
    fig.savefig(HERE / f"final-matrix{text['suffix']}.png", facecolor=SURFACE)
    plt.close(fig)


def decode_methods(text):
    blocks = 60                              # the history, drawn as 60 blocks
    picked = [3, 11, 17, 26, 38, 49, 58]     # fine10 keeps about 10% of the blocks
    split = 12                               # the CPU takes about 19% of the full history
    rows = [
        [GPU] * blocks,
        [GPU if i in picked else SKIP for i in range(blocks)],
        [CPU if i < split else GPU for i in range(blocks)],
        [(CPU if i < 20 else GPU) if i in picked else SKIP for i in range(blocks)],
    ]
    fig, ax = plt.subplots(figsize=(10, 5.0), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    ax.set_xlim(-24, blocks + 1)
    ax.set_ylim(-0.75, 4.5)
    height = 0.5
    for r, cells in enumerate(rows):
        y = 3 - r
        ax.add_patch(Rectangle((-23.5, y + height / 2 - 0.13), 0.9, 0.26, color=METHOD_COLORS[r], lw=0))
        ax.text(-21.8, y + height / 2, text["methods"][r], ha="left", va="center", fontsize=13.5, color=INK)
        for i, color in enumerate(cells):
            ax.add_patch(Rectangle((i + 0.06, y), 0.88, height, color=color, lw=0))
    arrow = dict(arrowstyle="-|>", color="white", lw=2.2, mutation_scale=18)
    mid = 1 + height / 2
    ax.annotate("", xy=(split - 0.3, mid), xytext=(0.6, mid), arrowprops=arrow)
    ax.annotate("", xy=(split + 0.3, mid), xytext=(blocks - 0.6, mid), arrowprops=arrow)
    ax.text(0, -0.25, "0", ha="left", va="top", fontsize=12, color=INK2)
    ax.text(blocks / 2, -0.25, text["position"], ha="center", va="top", fontsize=12, color=INK2)
    ax.text(blocks, -0.25, "N", ha="right", va="top", fontsize=12, color=INK2)
    for x, color, label in zip((0, 9, 18), (GPU, CPU, SKIP), text["legend"]):
        ax.add_patch(Rectangle((x, 3.98), 1.3, 0.26, color=color, lw=0))
        ax.text(x + 1.9, 4.11, label, ha="left", va="center", fontsize=12.5, color=INK)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    fig.savefig(HERE / f"decode-methods{text['suffix']}.png", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    for text in TEXT.values():
        use_font(text["fonts"])
        final_matrix(text)
        decode_methods(text)
