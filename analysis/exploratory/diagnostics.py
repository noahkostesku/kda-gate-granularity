"""
Post hoc diagnostics on the E1 and E2 runs, the data behind Figs. 8, 9 and A1 and the counts quoted with them
Not pre-registered, so no tests or verdicts, and it needs the raw run data (results-data-v1.tar.gz)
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
SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # one colour per seed
INK2 = "#52514e"  # axis colour, the same as in paper.mplstyle
COL_W, FULL_W = 3.5, 7.16  # printed widths in inches, one IEEE column and the full text width
PCT = 100  # accuracies are plotted in per cent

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


def paper_pdf(fig, name):
    """Save a figure as a PDF without a creation date, so a rerun gives the same file"""

    fig.savefig(OUT / name, metadata={"CreationDate": None})
    plt.close(fig)


# Fig. A1 and Fig. 8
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
    paper_pdf(fig, "a1_e1_b7_val_curves.pdf")


def paper_f8(rows):
    """Fig. 8, b7 test accuracy against the share of long-lived second-layer gate groups in E1, one point per run"""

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
    paper_pdf(fig, "1c_e1_b7_longlived_vs_acc.pdf")


# item 1, E1 band b7
def item1():
    """One row per E1 b7 run in 1_e1_b7_runs.csv, plus Figs. A1 and 8"""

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


# Fig. 9 data
def crossing_step(st, acc, level=LEARNED):
    """First eval step with validation accuracy above level, or None if it never gets there"""

    hit = np.flatnonzero(acc > level)
    return int(st[hit[0]]) if hit.size else None


def f9():
    """Data of Fig. 9, the first eval step at which b5 and b7 pass 50 % validation accuracy, per E2 m = 4 run"""

    rows = []
    for G in G_LEVELS:
        for s in SEEDS:
            r = run("E2_mtr-m4", G, s)
            t = r["test"]["per_band"]
            rows.append({"G": G, "seed": s, "step_b5_gt50": crossing_step(*curve(r, 5)), "step_b7_gt50": crossing_step(*curve(r, 7)), "test_b5": round(t["5"]["acc"], 4), "test_b7": round(t["7"]["acc"], 4)})
    write_csv("f9_m4_b5_b7_steps.csv", rows)
    return rows


if __name__ == "__main__":

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    OUT = Path(ap.parse_args().out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    r1 = item1()
    f9_rows = f9()
    # the counts the paper quotes with Figs. 8 and 9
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