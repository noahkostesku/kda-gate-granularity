"""Method figures for the paper (vector PDF), drawn from the repo's actual settings.

    python analysis/method_figures.py [--out figs]   # writes <out>/gate_dial.pdf and <out>/task.pdf

<out> defaults to ./figs (the paper's figure folder); copy both PDFs into the paper's figs/ folder.

gate_dial.pdf  the G dial: d_k from configs/base.yaml, G levels from configs/exp/e2.yaml
task.pdf       within-sequence mixture (E2, m = 4) vs the between-sequence control (E2-ctrl):
               bands from src/tasks.py, T from configs/base.yaml. Schematic: a few pairs per band,
               lags drawn log-uniformly inside each band (fixed rng), no data from any run.

Both are drawn at the printed size of one IEEE column (3.5 in) in the style of analysis/figures.py:
8 pt text, no title inside the figure, panel labels (a) and (b), one colour per lag band.
"""
import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Arc, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("figs")  # set from --out in __main__
sys.path.insert(0, str(ROOT / "src"))
from tasks import DEFAULT_BANDS  # noqa: E402

BASE = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
E2 = yaml.safe_load((ROOT / "configs" / "exp" / "e2.yaml").read_text())
D_K = BASE["model"]["head_dim"]
T = BASE["task"]["seq_len"]
G_LEVELS = sorted(E2["grid"][0]["axes"]["model.G"])
M4_BANDS = [0, 2, 5, 7]

# figures.py palette (categorical slots, fixed order), ink colours and band colours
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BAND_COLOUR = {0: SLOTS[0], 2: SLOTS[1], 5: SLOTS[2], 7: SLOTS[6]}
DIAL = "#6250d6"
COL_W = 3.5  # printed width in inches: one IEEE column
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "legend.frameon": False, "legend.handlelength": 1.6,
                     "legend.columnspacing": 1.4, "legend.handletextpad": 0.5})


def gate_dial():
    """gate_dial.pdf: how G splits the d_k key channels of a head into groups that share a gate."""
    fig = plt.figure(figsize=(COL_W, 2.3))
    # pipeline: the two highlighted steps are the only ones that change with G
    ax = fig.add_axes([0.005, 0.80, 0.99, 0.19])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 20)
    ax.axis("off")
    boxes = [("token", "$x_t$", False),
             ("gate", "projection", True),
             ("$G$ log-", "decays", False),
             ("repeat", "$\\times\\,d_k/G$", True),
             ("KDA", "kernel", False)]
    w, gap, x = 17.0, 3.75, 0.0
    for i, (top, bot, dial) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((x + 0.4, 1.2), w - 0.8, 17.6, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="#efedfb" if dial else "white",
                                    ec=DIAL if dial else MUTED, lw=0.7))
        ax.text(x + w / 2, 13.4, top, ha="center", va="center", color=INK, fontsize=7)
        ax.text(x + w / 2, 6.4, bot, ha="center", va="center", color=INK, fontsize=7)
        if i < len(boxes) - 1:
            ax.annotate("", (x + w + gap - 0.2, 10), (x + w + 0.2, 10),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.7, mutation_scale=6))
        x += w + gap
    # channel rows: one row per G, one block per gate group
    ax = fig.add_axes([0.275, 0.01, 0.72, 0.74])
    n = len(G_LEVELS)
    ax.set_xlim(0, D_K)
    ax.set_ylim(0, n)
    ax.axis("off")
    for row, G in enumerate(reversed(G_LEVELS)):
        y = row
        size = D_K // G
        for grp in range(G):
            col = DIAL if grp % 2 else "#c9c2f2"
            ax.add_patch(plt.Rectangle((grp * size + 0.06, y + 0.14), size - 0.12, 0.64,
                                       fc=col, ec="none"))
        sub = f"{G} $\\times$ {size} channel" + ("s" if size > 1 else "")
        ax.text(-0.7, y + 0.63, f"$G={G}$", ha="right", va="center", fontsize=7.5, color=INK)
        ax.text(-0.7, y + 0.25, sub, ha="right", va="center", fontsize=6.5, color=MUTED)
    fig.savefig(OUT / "gate_dial.pdf")
    plt.close(fig)


def place(rng, lags, used):
    """Write positions with write + lag < T and no shared event position; longest lag first."""
    out = []
    for L in sorted(lags, reverse=True):
        for _ in range(10000):
            p = int(rng.integers(0, T - L - 1))
            ev = {p, p + 1, p + L, p + L + 1}
            if not ev & used:
                used |= ev
                out.append((p, L))
                break
    return out


def lag_in(rng, b):
    """A lag drawn log-uniformly inside band b."""
    lo, hi = DEFAULT_BANDS[b]
    return int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))


def draw_seq(ax, y, pairs, colours):
    """Draw one sequence as a line at height y, with an arc from each pair's write to its query."""
    ax.plot([0, T], [y, y], color=GRID, lw=3.0, solid_capstyle="round", zorder=1)
    for (p, L), c in zip(pairs, colours):
        h = 0.08 + 0.05 * math.log2(L / 8)
        ax.add_patch(Arc((p + L / 2, y), L, 2 * h, theta1=0, theta2=180, color=c, lw=0.8,
                         zorder=2))
        ax.plot(p, y, "o", ms=2.4, color=c, zorder=3)
        ax.plot(p + L, y, "D", ms=2.2, color=c, zorder=3)


def task():
    """task.pdf: within-sequence mixture vs the between-sequence control, as a schematic."""
    rng = np.random.default_rng(4451)
    per_band = 2
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.4), gridspec_kw={"height_ratios": [1, 3.9]})
    colour = {b: BAND_COLOUR[b] for b in M4_BANDS}
    # (a) within-sequence mixture
    ax = axes[0]
    lags = [(b, lag_in(rng, b)) for b in M4_BANDS for _ in range(per_band)]
    used = set()
    pairs, cols = [], []
    for b, L in sorted(lags, key=lambda x: -x[1]):
        pl = place(rng, [L], used)
        pairs += pl
        cols.append(colour[b])
    draw_seq(ax, 0, pairs, cols)
    ax.set_title("(a) Within-sequence mixture", loc="left", color=INK)
    # (b) between-sequence control
    ax2 = axes[1]
    for row, b in enumerate(M4_BANDS):
        used = set()
        pl = place(rng, [lag_in(rng, b) for _ in range(per_band + 1)], used)
        draw_seq(ax2, -row * 0.8, pl, [colour[b]] * len(pl))
        ax2.text(-25, -row * 0.8, f"sequence {row + 1}", ha="right", va="center", fontsize=7,
                 color=MUTED)
    ax2.set_title("(b) Between-sequence control", loc="left", color=INK)
    for a, ylim in ((ax, (-0.2, 0.6)), (ax2, (-2.6, 0.6))):
        a.set_xlim(-400, T + 15)
        a.set_ylim(*ylim)
        a.axis("off")
    ax.text(-25, 0, "one sequence", ha="right", va="center", fontsize=7, color=MUTED)
    # one legend below: bands in the first two rows, the two markers in the third
    band = {b: plt.Line2D([], [], color=colour[b], lw=1.2,
                          label=f"b{b} (lags {DEFAULT_BANDS[b][0]:,}–{DEFAULT_BANDS[b][1]:,})")
            for b in M4_BANDS}
    write = plt.Line2D([], [], ls="", marker="o", ms=3, color=MUTED, label="write: key, value")
    query = plt.Line2D([], [], ls="", marker="D", ms=3, color=MUTED, label="query: key → value")
    handles = [band[0], band[5], write, band[2], band[7], query]  # filled column by column
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.26, hspace=0.42)
    fig.savefig(OUT / "task.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs", help="output folder (default: ./figs)")
    OUT = Path(ap.parse_args().out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    gate_dial()
    task()
    print(f"gate_dial.pdf, task.pdf -> {OUT} (d_k = {D_K}, G = {G_LEVELS}, T = {T})")
