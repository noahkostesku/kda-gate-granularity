"""
Post hoc diagnostics on the E1 and E2 runs, the data behind Figs. 7, A1 and A2 and the counts quoted with them
Not pre-registered, so no tests or verdicts, and it needs the raw run data (results-data-v2.tar.gz)
"""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # draw to files without a screen
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/runs"    # per-run records, one folder per cluster
GATES = ROOT / "results/gates"  # per-run gate summaries, one folder per cluster
OUT = ROOT / "results/final/exploratory"  # set from --out below
SEEDS = range(8)
G_LEVELS = (1, 2, 4, 8, 16, 32)
CHANCE = 1 / 256
LEARNED = 0.5  # a band counts as learned once its validation accuracy passes 50 %
B7_LO = 724    # shortest lag of band b7
B5_LAG, B7_LAG = (244, 344), (724, 1024)  # lag spans of bands b5 and b7, for the Fig. A2 legend
B5_COLOR, B7_COLOR = "#1baf7a", "#6250d6"  # b5 green, b7 purple, matching the seed palette slots
BUDGET_K = 30  # training budget in thousands of steps; a band unlearned by here sits in the "never" lane
SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # one colour per seed
INK2 = "#52514e"  # axis colour, the same as in paper.mplstyle
COL_W, FULL_W = 3.5, 7.16  # printed widths in inches, one IEEE column and the full text width
PCT = 100  # accuracies are plotted in per cent

matplotlib.font_manager.fontManager.addfont(Path(__file__).parent.parent / "fonts" / "Inter-Regular.ttf")  # the typeface paper.mplstyle names
plt.style.use(Path(__file__).parent.parent / "paper.mplstyle")  # the paper's figure style, shared by every figure script


def find(base: Path, name: str) -> Path:

    """A run's file in whichever cluster folder holds it"""
    return next(base.glob(f"*/{name}"))


def run(exp_task: str, G: int, seed: int) -> dict:
    """The record of one one-head run"""

    return json.loads(find(RUNS, f"{exp_task}_H1dk32_G{G}_lr3e-3_s{seed}_a1.json").read_text())


def curve(r: dict, band: int):
    """Validation steps and accuracies of one band through training"""

    st = np.array([c["step"] for c in r["val_curve"]])
    acc = np.array([c["per_band"][str(band)]["acc"] for c in r["val_curve"]])
    return st, acc


def at(st, acc, step):
    """Validation accuracy at the first eval step at or after step"""

    return float(acc[min(np.searchsorted(st, step), len(st) - 1)])


def write_csv(name, rows):
    """Write rows to OUT/name as a csv table"""

    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paper_png(fig, name):
    """Save a figure as a PNG"""

    fig.savefig(OUT / name)
    plt.close(fig)


# Fig. A1 and Fig. 7
def paper_a1(curves):
    """Fig. A1, validation accuracy on b7 through training in E1, one panel per G and one line per seed"""

    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), sharey=True)
    for j, (ax, G) in enumerate(zip(axes, (1, 8, 32))):
        for s in SEEDS:
            st, acc = curves[(G, s)]
            ax.plot(st / 1000, PCT * acc, color=SEED_COLORS[s], lw=0.9)
        ax.axhline(PCT * CHANCE, color=INK2, lw=0.6, ls=":")  # chance level
        ax.set_title(f"({chr(97 + j)}) G = {G}", loc="left")
    axes[0].set_ylabel("Validation accuracy on b7 (%)")
    axes[0].set_ylim(-2, 102)
    axes[0].set_yticks(range(0, 101, 20))
    fig.supxlabel("Training step (thousands)")
    fig.legend([plt.Line2D([], [], color=c, lw=1.2) for c in SEED_COLORS], [f"seed {s}" for s in SEEDS], loc="outside upper center", ncol=len(SEEDS))
    paper_png(fig, "a1_e1_b7_val_curves.png")


def paper_f8(rows):
    """Fig. 7, b7 test accuracy against the share of long-lived second-layer gate groups in E1, one point per run"""

    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for G, mk in ((8, "s"), (32, "o")):
        sub = [r for r in rows if r["G"] == G]
        ax.scatter([r["L1_frac_hl_ge_724"] for r in sub], [PCT * r["test_b7"] for r in sub], marker=mk, s=24, color=[SEED_COLORS[r["seed"]] for r in sub], edgecolor="white", lw=0.6)
    ax.set_xlabel(f"Second-layer gate groups with half-life ≥ {B7_LO} (share)")
    ax.set_ylabel("Test accuracy on b7 (%)")
    ax.set_xlim(0, 1)
    ax.set_ylim(-2, 102)
    ax.set_yticks(range(0, 101, 20))
    fig.legend([plt.Line2D([], [], ls="", marker=mk, ms=4.5, color=INK2) for mk in ("s", "o")], ["G = 8", "G = 32"], loc="outside upper center", ncol=2)
    paper_png(fig, "1c_e1_b7_longlived_vs_acc.png")


# item 1, E1 band b7
def item1():
    """One row per E1 b7 run in 1_e1_b7_runs.csv, plus Figs. A1 and 7"""

    rows, curves = [], {}
    for G in (1, 8, 32):
        for s in SEEDS:
            r = run("E1_mtrb7-m1", G, s)
            st, acc = curve(r, 7)
            curves[(G, s)] = (st, acc)
            late = st >= 25000  # the last 5,000 steps
            hl = np.load(find(GATES, f"{r['run_name']}.npz"))["group_half_life"][:, 0, :]  # half-lives by layer and group
            rows.append({
                "G": G, "seed": s, "test_b7": round(r["test"]["per_band"]["7"]["acc"], 4),
                "val_b7_20k": round(at(st, acc, 20000), 4), "val_b7_25k": round(at(st, acc, 25000), 4),
                "val_b7_30k": round(float(acc[-1]), 4), "val_b7_max": round(float(acc.max()), 4),
                "slope_last5k_per_1k_steps": round(float(np.polyfit(st[late] / 1000, acc[late], 1)[0]), 4),
                "steps_to_leave_chance": r["steps_to_leave_chance_per_band"]["7"],
                "L0_groups_hl_ge_724": int((hl[0] >= B7_LO).sum()),
                "L1_groups_hl_ge_724": int((hl[1] >= B7_LO).sum()),
                "L0_frac_hl_ge_724": round(float((hl[0] >= B7_LO).mean()), 3),
                "L1_frac_hl_ge_724": round(float((hl[1] >= B7_LO).mean()), 3),
                "L0_median_hl": round(float(np.median(hl[0])), 2),
                "L1_median_hl": round(float(np.median(hl[1])), 2),
            })
    paper_a1(curves)
    write_csv("1_e1_b7_runs.csv", rows)
    paper_f8([r for r in rows if r["G"] in (8, 32)])
    return rows


# Fig. A2 data
def crossing_step(st, acc, level=LEARNED):
    """First eval step with validation accuracy above level, or None if it never gets there"""

    hit = np.flatnonzero(acc > level)
    return int(st[hit[0]]) if hit.size else None


def _step_k(v):
    """A crossing step in thousands, or None, from either an int (pipeline) or a csv string"""

    return None if v in (None, "", "None") else int(v) / 1000


def paper_f9(rows):
    """Fig. A2, the first eval step at which b5 and b7 pass 50 % validation accuracy, one panel per G and
    one row per seed; a band not learned within the budget sits hollow in the grey "never" lane"""

    never_x = BUDGET_K + 4         # centre of the "never" lane, past the budget
    nx5, nx7 = never_x - 1, never_x + 1  # the two bands' hollow markers, nudged apart so both read
    by = {(int(r["G"]), int(r["seed"])): r for r in rows}
    Gs = sorted({int(r["G"]) for r in rows})
    fig, axes = plt.subplots(1, len(Gs), figsize=(FULL_W, 1.9), sharey=True)
    for j, (ax, G) in enumerate(zip(axes, Gs)):
        ax.axvspan(never_x - 3, never_x + 3, color="#e4e3df", zorder=0)  # the grey "never" lane
        for s in SEEDS:
            r = by.get((G, s))
            if r is None:
                continue
            x5, x7 = _step_k(r["step_b5_gt50"]), _step_k(r["step_b7_gt50"])
            px5 = x5 if x5 is not None else nx5
            px7 = x7 if x7 is not None else nx7
            if x5 is not None or x7 is not None:  # a span only where a band was learned; both-never is no gap, so no line
                ax.plot([px5, px7], [s, s], color=INK2, lw=0.6, zorder=1)  # dumbbell: b5 -> b7, or learned -> never lane
            ax.scatter([px5], [s], marker="o", s=22, zorder=3, lw=0.8,
                       color=B5_COLOR if x5 is not None else "white", edgecolor=B5_COLOR if x5 is not None else INK2)
            ax.scatter([px7], [s], marker="D", s=20, zorder=3, lw=0.8,
                       color=B7_COLOR if x7 is not None else "white", edgecolor=B7_COLOR if x7 is not None else INK2)
        ax.set_title(f"({chr(97 + j)}) G = {G}", loc="left")
        ax.set_xticks([0, 10, 20, never_x])
        ax.set_xticklabels(["0", "10", "20", "never"])
        ax.set_xlim(-2, never_x + 4)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Seed")
    axes[0].set_yticks(list(SEEDS))
    axes[0].set_ylim(max(SEEDS) + 0.6, min(SEEDS) - 0.6)  # seed 0 at the top
    fig.supxlabel("First evaluation step above 50 % validation accuracy (thousands)")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4.5, color=B5_COLOR),
               plt.Line2D([], [], ls="", marker="D", ms=4.5, color=B7_COLOR),
               plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec=INK2, mew=0.8)]
    labels = [f"b5 (lags {B5_LAG[0]}–{B5_LAG[1]:,})", f"b7 (lags {B7_LAG[0]}–{B7_LAG[1]:,})",
              f"not reached in {BUDGET_K * 1000:,} steps"]
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    paper_png(fig, "f9_m4_b5_b7_learn_step.png")


def f9():
    """Data of Fig. A2, the first eval step at which b5 and b7 pass 50 % validation accuracy, per E2 m = 4 run"""

    rows = []
    for G in G_LEVELS:
        for s in SEEDS:
            r = run("E2_mtr-m4", G, s)
            t = r["test"]["per_band"]
            rows.append({"G": G, "seed": s, "step_b5_gt50": crossing_step(*curve(r, 5)), "step_b7_gt50": crossing_step(*curve(r, 7)), "test_b5": round(t["5"]["acc"], 4), "test_b7": round(t["7"]["acc"], 4)})
    write_csv("f9_m4_b5_b7_steps.csv", rows)
    paper_f9(rows)
    return rows


if __name__ == "__main__":

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    OUT = Path(ap.parse_args().out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    r1 = item1()
    f9_rows = f9()
    # the counts the paper quotes with Figs. 7 and A2
    for G in (1, 8, 32):
        sub = [r for r in r1 if r["G"] == G]
        print(f"E1 b7 G={G}: test b7 >= 0.5 in {sum(r['test_b7'] >= 0.5 for r in sub)}/8; "
              f"L1 groups hl>=724 median {np.median([r['L1_frac_hl_ge_724'] for r in sub]):.2f}")
    b5 = [r for r in f9_rows if r["step_b5_gt50"] is not None]
    b57 = [r for r in b5 if r["step_b7_gt50"] is not None]
    print(f"F9 (E2 m=4, > 50 % val acc): b5 reached in {len(b5)}/48, b7 in "
          f"{sum(r['step_b7_gt50'] is not None for r in f9_rows)}/48, both in {len(b57)}; "
          f"b5 first in {sum(r['step_b5_gt50'] < r['step_b7_gt50'] for r in b57)}/{len(b57)}, "
          f"median gap {int(np.median([r['step_b7_gt50'] - r['step_b5_gt50'] for r in b57]))}"
          " steps; b7 without b5: "
          f"{sum(r['step_b7_gt50'] is not None and r['step_b5_gt50'] is None for r in f9_rows)}")