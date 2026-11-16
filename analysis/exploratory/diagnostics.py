"""Exploratory diagnostics on the E1 and E2 runs: training curves, learned half-lives, band order.

POST HOC, EXPLORATORY. Not pre-registered: no test, no verdict, outside Holm. Items 1 and 2 were
written on 2026-11-11, after the interim H1, H2a and H5 results (H100 runs only) had been viewed,
to look into two things those results showed: G = 32 doing worse than G = 1 on band b7 alone
(E1), and b7 almost never being learned at m = 2 (E2). F9 and A1 were added on 2026-11-14, after
the final analysis (tag results-v1). Read-only: no runs, no change to any registered analysis.
Logged in DEVIATIONS.md ("Observations") and prereg.md section 11.

    python analysis/exploratory/diagnostics.py [--out results/final/exploratory]

Reads the per-run JSONs (results/runs/<cluster>/, val_curve every 100 steps per band) and the gate
summaries (results/gates/<cluster>/, group_half_life over 256 test sequences) of the E1 and E2
runs, which are all on Fir H100. Writes figures and csv tables to --out.
  Item 1  E1 band b7, G in {1, 8, 32}: 1_e1_b7_runs.csv, 1a (val curves), 1b (half-lives),
          1c (long-lived fraction vs accuracy; the paper's F8: 1c_e1_b7_longlived_vs_acc.png/.pdf)
  Item 2  E2 m = 2 vs m = 4: 2_config_check.csv, 2_m2_b7_per_run.csv, 2_m4_band_order.csv, 2a, 2b
  F9      E2 m = 4, per run: first eval step at which b5 and b7 exceed 50 % validation accuracy
          (f9_m4_b5_b7_steps.csv, f9_m4_b5_b7_learn_step.png/.pdf)
  A1      the item-1 val curves (1a) as a vector figure: a1_e1_b7_val_curves.pdf
The paper takes the three PDFs (F8, F9, A1). They are drawn separately from the PNGs, from the
same rows and curves, at the paper's printed size and in the style of analysis/figures.py: 8 pt
text, accuracy in per cent, no title inside the figure, one legend above the panels. The PNGs are
the diagnostics as first made.

History. Until 2026-11-14 this file was results/interim_2026-11-11/diagnostics/diagnostics.py
(untracked; sha256 83772944004ac1f266c15906c62d38b2329b952d72e49d71cd1621ea5d7f0c92) and read
results/runs/fir and results/gates/fir directly. Items 1 and 2 are unchanged apart from where
files are read and written; on the final data they reproduce the 2026-11-11 outputs byte for byte
(E1 and E2 did not change after that date). One exception since 2026-11-15: the x-axis label of 1c
reads "second layer: ..." instead of "layer 1: ..." (layers were counted from zero). Its plotted
data are unchanged. Also since 2026-11-15: 1c has a PDF as well, and the three PDFs are the
paper's figures (see above). Every csv and PNG is unchanged.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/runs"    # <cluster>/<run>.json
GATES = ROOT / "results/gates"  # <cluster>/<run>.npz
OUT = ROOT / "results/final/exploratory"  # set from --out in __main__
SEEDS = range(8)
G_LEVELS = (1, 2, 4, 8, 16, 32)
CHANCE = 1 / 256
LEARNED = 0.5  # F9: a band counts as learned once its val accuracy exceeds 50 %
B7_LO, B7_HI = 724, 1024

# reference categorical palette (dataviz skill, light mode), fixed order: slot i = seed i
SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BAND_COLORS = {0: "#2a78d6", 2: "#eb6834", 5: "#1baf7a", 7: "#6250d6"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 8, "axes.titlesize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "lines.linewidth": 1.2,
})

# The paper's figures (F8, F9, A1): the style block of analysis/figures.py on a white page, drawn
# at the printed size (one IEEE column or the full text width) so that the paper includes them
# unscaled. Accuracies are in per cent, as in the text.
COL_W, FULL_W = 3.5, 7.16
PCT = 100
PAPER = {
    "figure.constrained_layout.use": True, "savefig.bbox": "standard",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "figure.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "grid.linewidth": 0.5,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "legend.handlelength": 1.6,
    "legend.columnspacing": 1.4, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.1,
}


def find(base: Path, name: str) -> Path:
    """<base>/<cluster>/<name>: a run's file, in whichever cluster folder holds it."""
    hits = sorted(base.glob(f"*/{name}"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{name}: {len(hits)} files under {base}")
    return hits[0]


def run(exp_task: str, G: int, seed: int) -> dict:
    return json.loads(find(RUNS, f"{exp_task}_H1dk32_G{G}_lr3e-3_s{seed}_a1.json").read_text())


def curve(r: dict, band: int):
    st = np.array([c["step"] for c in r["val_curve"]])
    acc = np.array([c["per_band"][str(band)]["acc"] for c in r["val_curve"]])
    return st, acc


def at(st, acc, step):
    return float(acc[min(np.searchsorted(st, step), len(st) - 1)])


def write_csv(name, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def seed_legend(fig, y=-0.04):
    handles = [plt.Line2D([], [], color=c, lw=1.6) for c in SEED_COLORS]
    fig.legend(handles, [f"seed {s}" for s in SEEDS], loc="upper center", ncol=8,
               bbox_to_anchor=(0.5, y))


# ---------------------------------------------------------------------- the paper's figures
def paper_pdf(fig, name):
    """Save a paper figure as a vector PDF without a creation date (a rerun reproduces it)."""
    fig.savefig(OUT / name, metadata={"CreationDate": None})
    plt.close(fig)


def paper_a1(curves):
    """A1: validation accuracy on b7 through training, E1, one panel per G, one line per seed.
    curves[(G, seed)] = (steps, accuracy), as plotted in 1a."""
    with plt.rc_context(PAPER):
        fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), sharey=True)
        for j, (ax, G) in enumerate(zip(axes, (1, 8, 32))):
            for s in SEEDS:
                st, acc = curves[(G, s)]
                ax.plot(st / 1000, PCT * acc, color=SEED_COLORS[s], lw=0.9)
            ax.axhline(PCT * CHANCE, color=INK2, lw=0.6, ls=":")
            ax.set_title(f"({chr(97 + j)}) G = {G}", loc="left")
        axes[0].set_ylabel("Validation accuracy on b7 (%)")
        axes[0].set_ylim(-2, 102)
        axes[0].set_yticks(range(0, 101, 20))
        fig.supxlabel("Training step (thousands)")
        fig.legend([plt.Line2D([], [], color=c, lw=1.2) for c in SEED_COLORS],
                   [f"seed {s}" for s in SEEDS], loc="outside upper center", ncol=len(SEEDS))
        paper_pdf(fig, "a1_e1_b7_val_curves.pdf")


def paper_f8(rows):
    """F8: b7 test accuracy against the share of long-lived second-layer groups, E1, G = 8 and
    32, one point per run (the rows plotted in 1c). Colours are seeds, as in A1."""
    with plt.rc_context(PAPER):
        fig, ax = plt.subplots(figsize=(COL_W, 2.2))
        for G, mk in ((8, "s"), (32, "o")):
            sub = [r for r in rows if r["G"] == G]
            ax.scatter([r["L1_frac_hl_ge_724"] for r in sub], [PCT * r["test_b7"] for r in sub],
                       marker=mk, s=24, color=[SEED_COLORS[r["seed"]] for r in sub],
                       edgecolor="white", lw=0.6)
        ax.set_xlabel(f"Second-layer gate groups with half-life ≥ {B7_LO} (share)")
        ax.set_ylabel("Test accuracy on b7 (%)")
        ax.set_xlim(0, 1)
        ax.set_ylim(-2, 102)
        ax.set_yticks(range(0, 101, 20))
        fig.legend([plt.Line2D([], [], ls="", marker=mk, ms=4.5, color=INK2) for mk in ("s", "o")],
                   ["G = 8", "G = 32"], loc="outside upper center", ncol=2)
        paper_pdf(fig, "1c_e1_b7_longlived_vs_acc.pdf")


def paper_f9(rows):
    """F9: per E2 m = 4 run, the first eval step at which b5 and b7 pass 50 % validation accuracy
    (the rows of f9_m4_b5_b7_steps.csv), one panel per G, one row per seed."""
    never = {5: 32.9, 7: 35.9}        # lane positions, as in the PNG
    dodge = {5: -0.14, 7: 0.14}
    marker = {5: "o", 7: "D"}
    with plt.rc_context(PAPER):
        fig, axes = plt.subplots(1, len(G_LEVELS), figsize=(FULL_W, 1.85), sharex=True, sharey=True)
        for j, (ax, G) in enumerate(zip(axes, G_LEVELS)):
            ax.axvspan(31.2, 37.6, color=GRID, lw=0, zorder=0)
            for r in (r for r in rows if r["G"] == G):
                y = r["seed"]
                x = {b: (r[f"step_b{b}_gt50"] / 1000 if r[f"step_b{b}_gt50"] is not None else never[b])
                     for b in (5, 7)}
                ax.plot([x[5], x[7]], [y, y], color=INK2, lw=0.6, alpha=0.55, zorder=1)
                for b in (5, 7):
                    reached = r[f"step_b{b}_gt50"] is not None
                    ax.plot(x[b], y + dodge[b], marker[b], ms=4.2 if b == 5 else 3.8, zorder=3,
                            mfc=BAND_COLORS[b] if reached else "white",
                            mec="white" if reached else BAND_COLORS[b], mew=0.6 if reached else 0.9)
            ax.set_title(f"({chr(97 + j)}) G = {G}", loc="left")
            ax.set_xlim(-1.5, 38.2)
            ax.set_xticks([0, 10, 20, 34.4], ["0", "10", "20", "never"])
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
        axes[0].set_ylim(7.6, -0.6)  # seed 0 at the top
        axes[0].set_yticks(list(SEEDS), [str(s) for s in SEEDS])
        axes[0].set_ylabel("Seed")
        fig.supxlabel("First evaluation step above 50 % validation accuracy (thousands)")
        handles = [plt.Line2D([], [], ls="", marker=marker[5], ms=4.2, mfc=BAND_COLORS[5], mec="white"),
                   plt.Line2D([], [], ls="", marker=marker[7], ms=3.8, mfc=BAND_COLORS[7], mec="white"),
                   plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=INK2, mew=0.9)]
        fig.legend(handles, ["b5 (lags 244–344)", "b7 (lags 724–1,024)", "not reached in 30,000 steps"],
                   loc="outside upper center", ncol=3)
        paper_pdf(fig, "f9_m4_b5_b7_learn_step.pdf")


# ------------------------------------------------------------------------------------- item 1
def item1():
    rows, curves = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, G in zip(axes, (1, 8, 32)):
        for s in SEEDS:
            r = run("E1_mtrb7-m1", G, s)
            st, acc = curve(r, 7)
            curves[(G, s)] = (st, acc)
            ax.plot(st / 1000, acc, color=SEED_COLORS[s])
            late = st >= 25000
            z = np.load(find(GATES, f"{r['run_name']}.npz"))
            hl = z["group_half_life"][:, 0, :]  # [layer, G]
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
        ax.axhline(CHANCE, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"E1 b7, G = {G}")
        ax.set_xlabel("training step (k)")
    axes[0].set_ylabel("val accuracy, band b7 (lags 724-1024)")
    axes[0].set_ylim(-0.02, 1.02)
    seed_legend(fig, y=0.0)
    fig.savefig(OUT / "1a_e1_b7_val_curves.png")
    plt.close(fig)
    paper_a1(curves)
    write_csv("1_e1_b7_runs.csv", rows)

    # half-lives: every group of every run, per layer, G = 1 / 8 / 32
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for L, ax in enumerate(axes):
        for gi, G in enumerate((1, 8, 32)):
            for s in SEEDS:
                hl = np.load(find(GATES, f"E1_mtrb7-m1_H1dk32_G{G}_lr3e-3_s{s}_a1.npz"))["group_half_life"][L, 0]
                x = gi * 9 + s + np.random.default_rng([G, s, L]).uniform(-0.25, 0.25, hl.size)
                ax.scatter(x, np.clip(hl, 1e-2, 1e10), s=9, color=SEED_COLORS[s], alpha=0.8, lw=0)
        ax.axhspan(B7_LO, B7_HI, color="#6250d6", alpha=0.12, lw=0)
        ax.text(-1.6, 860, "b7 lags", va="center", ha="left", color=INK2, fontsize=7)
        ax.set_yscale("log")
        ax.set_xticks([3.5, 12.5, 21.5], ["G = 1", "G = 8", "G = 32"])
        ax.grid(axis="x", visible=False)
        ax.set_title(f"layer {L}: group half-lives (1 dot per group; seeds 0-7 left to right)")
    axes[0].set_ylabel("half-life (tokens, log; clipped to [1e-2, 1e10])")
    seed_legend(fig, y=0.0)
    fig.savefig(OUT / "1b_e1_b7_half_lives.png")
    plt.close(fig)

    # accuracy vs fraction of long-lived second-layer groups (hl[1]), G = 8 and G = 32
    g32 = [r for r in rows if r["G"] in (8, 32)]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for G, mk in ((8, "s"), (32, "o")):
        sub = [r for r in g32 if r["G"] == G]
        ax.scatter([r["L1_frac_hl_ge_724"] for r in sub], [r["test_b7"] for r in sub], marker=mk,
                   s=28, color=[SEED_COLORS[r["seed"]] for r in sub], edgecolor=SURFACE, lw=1,
                   label=f"G = {G}")
    ax.set_xlabel(f"second layer: fraction of groups with half-life ≥ {B7_LO}")
    ax.set_ylabel("test accuracy b7")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.02)
    leg = ax.legend(loc="lower right")
    for h in leg.legend_handles:
        h.set_color(INK2)
    ax.set_title("E1 b7: long-lived fraction vs accuracy\n(colour = seed; G = 1: fraction 1.0, acc 0.87-0.99)")
    fig.savefig(OUT / "1c_e1_b7_longlived_vs_acc.png")
    plt.close(fig)
    paper_f8(g32)
    return rows


# ------------------------------------------------------------------------------------- item 2
def item2():
    # config check: E1 b7 vs E2 m=2 vs E2 m=4 (seed 0, G = 1)
    cfg_rows = []
    for name in ("E1_mtrb7-m1", "E2_mtr-m2", "E2_mtr-m4"):
        r = run(name, 1, 0)
        t = r["config"]["task"]
        for b, v in sorted(r["test"]["per_band"].items(), key=lambda kv: int(kv[0])):
            cfg_rows.append({
                "run": r["run_name"], "condition": f"{r['condition_id']} {r['condition']}",
                "band_ids": t["band_ids"], "n_pairs": t["n_pairs"], "pairs_per_band": t["n_pairs"] // len(t["band_ids"]),
                "seq_len": t["seq_len"], "key_cue": t["key_cue"], "band": b, "lag_lo": v["lag_lo"],
                "lag_hi": v["lag_hi"], "test_n_queries": v["n_queries"], "test_set_pinned": r["test_set_pinned"],
                "lr": r["config"]["train"]["lr"], "steps": r["config"]["train"]["steps"],
            })
    write_csv("2_config_check.csv", cfg_rows)

    # b7 learning at m=2, every G and seed
    m2 = []
    for G in (1, 2, 4, 8, 16, 32):
        for s in SEEDS:
            r = run("E2_mtr-m2", G, s)
            st, a7 = curve(r, 7)
            m2.append({"G": G, "seed": s, "test_b0": round(r["test"]["per_band"]["0"]["acc"], 4),
                       "test_b7": round(r["test"]["per_band"]["7"]["acc"], 4),
                       "val_b7_max": round(float(a7.max()), 4), "val_b7_max_step": int(st[a7.argmax()]),
                       "b7_steps_to_leave_chance": r["steps_to_leave_chance_per_band"]["7"]})
    write_csv("2_m2_b7_per_run.csv", m2)

    # m=4 band ordering: does b7 ever escape chance before b5?
    m4 = []
    for G in (1, 2, 4, 8, 16, 32):
        for s in SEEDS:
            r = run("E2_mtr-m4", G, s)
            lc, t = r["steps_to_leave_chance_per_band"], r["test"]["per_band"]
            m4.append({"G": G, "seed": s, **{f"leave_chance_b{b}": lc[str(b)] for b in (0, 2, 5, 7)},
                       **{f"test_b{b}": round(t[str(b)]["acc"], 4) for b in (0, 2, 5, 7)}})
    write_csv("2_m4_band_order.csv", m4)

    # per-band val curves: m=2 vs m=4 x G = 1 vs 32, one line per seed and band
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    for i, m in enumerate((2, 4)):
        for j, G in enumerate((1, 32)):
            ax = axes[i, j]
            bands = (0, 7) if m == 2 else (0, 2, 5, 7)
            for s in SEEDS:
                r = run(f"E2_mtr-m{m}", G, s)
                for b in bands:
                    st, acc = curve(r, b)
                    ax.plot(st / 1000, acc, color=BAND_COLORS[b], lw=0.9, alpha=0.75)
            ax.axhline(CHANCE, color=INK2, lw=0.8, ls=":")
            ax.set_title(f"E2 m = {m}, G = {G} (8 seeds)")
    for ax in axes[1]:
        ax.set_xlabel("training step (k)")
    for ax in axes[:, 0]:
        ax.set_ylabel("val accuracy")
    axes[0, 0].set_ylim(-0.02, 1.02)
    handles = [plt.Line2D([], [], color=c, lw=1.6) for c in BAND_COLORS.values()]
    labels = ["b0 (16-22)", "b2 (48-67)", "b5 (244-344)", "b7 (724-1024)"]
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(OUT / "2a_m2_vs_m4_per_band_curves.png")
    plt.close(fig)

    # b7 alone, per seed: E1 b7 vs E2 m=2 vs E2 m=4, at G = 1 and G = 32
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharex=True, sharey=True)
    for i, G in enumerate((1, 32)):
        for j, (name, label) in enumerate((("E1_mtrb7-m1", "E1 b7 only (128 b7 pairs)"),
                                           ("E2_mtr-m2", "E2 m = 2 (64 b7 pairs)"),
                                           ("E2_mtr-m4", "E2 m = 4 (32 b7 pairs)"))):
            ax = axes[i, j]
            for s in SEEDS:
                st, acc = curve(run(name, G, s), 7)
                ax.plot(st / 1000, acc, color=SEED_COLORS[s])
            ax.axhline(CHANCE, color=INK2, lw=0.8, ls=":")
            ax.set_title(f"{label}, G = {G}")
    for ax in axes[1]:
        ax.set_xlabel("training step (k)")
    for ax in axes[:, 0]:
        ax.set_ylabel("val accuracy, band b7")
    axes[0, 0].set_ylim(-0.02, 1.02)
    seed_legend(fig, y=0.0)
    fig.savefig(OUT / "2b_b7_curves_e1_m2_m4.png")
    plt.close(fig)
    return m2, m4


# ----------------------------------------------------------------------------------------- F9
def crossing_step(st, acc, level=LEARNED):
    """First eval step with val accuracy above level; None if it never gets there."""
    hit = np.flatnonzero(acc > level)
    return int(st[hit[0]]) if hit.size else None


def f9():
    """F9: per E2 m=4 run, the first eval step at which b5 and b7 exceed 50 % val accuracy."""
    rows = []
    for G in G_LEVELS:
        for s in SEEDS:
            r = run("E2_mtr-m4", G, s)
            t = r["test"]["per_band"]
            rows.append({"G": G, "seed": s, "step_b5_gt50": crossing_step(*curve(r, 5)),
                         "step_b7_gt50": crossing_step(*curve(r, 7)),
                         "test_b5": round(t["5"]["acc"], 4), "test_b7": round(t["7"]["acc"], 4)})
    write_csv("f9_m4_b5_b7_steps.csv", rows)

    # one panel per G, one row per seed: b5 and b7 joined by a line (dumbbell); a band that never
    # passes 50 % within the budget sits in the "never" lane as a hollow marker
    budget = 30.0                     # k steps
    never = {5: 32.9, 7: 35.9}        # lane positions, b5 left of b7 so the two never overlap
    dodge = {5: -0.14, 7: 0.14}       # b5 just above the row line, b7 just below: both stay visible
    marker = {5: "o", 7: "D"}
    fig, axes = plt.subplots(1, len(G_LEVELS), figsize=(9.6, 2.7), sharex=True, sharey=True)
    for ax, G in zip(axes, G_LEVELS):
        ax.axvspan(31.2, 37.6, color=GRID, lw=0, zorder=0)
        for r in (r for r in rows if r["G"] == G):
            y = r["seed"]
            x = {b: (r[f"step_b{b}_gt50"] / 1000 if r[f"step_b{b}_gt50"] is not None else never[b])
                 for b in (5, 7)}
            ax.plot([x[5], x[7]], [y, y], color=INK2, lw=0.8, alpha=0.55, zorder=1)
            for b in (5, 7):
                reached = r[f"step_b{b}_gt50"] is not None
                ax.plot(x[b], y + dodge[b], marker[b], ms=5.5 if b == 5 else 5.0, zorder=3,
                        mfc=BAND_COLORS[b] if reached else SURFACE,
                        mec=SURFACE if reached else BAND_COLORS[b], mew=1.0 if reached else 1.3)
        ax.set_title(f"G = {G}")
        ax.set_xlim(-1.5, 38.2)
        ax.set_xticks([0, 10, 20, 34.4], ["0", "10", "20", "never"])
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylim(7.6, -0.6)  # seed 0 at the top
    axes[0].set_yticks(list(SEEDS), [f"s{s}" for s in SEEDS])
    axes[0].set_ylabel("seed")
    fig.supxlabel("first eval step with validation accuracy > 50 % "
                  f"(k steps; grey lane: not within the {budget:.0f}k budget)", fontsize=8, y=0.07)
    handles = [plt.Line2D([], [], ls="", marker=marker[5], ms=5.5, mfc=BAND_COLORS[5], mec=SURFACE),
               plt.Line2D([], [], ls="", marker=marker[7], ms=5.0, mfc=BAND_COLORS[7], mec=SURFACE),
               plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc=SURFACE, mec=INK2, mew=1.3)]
    fig.legend(handles, ["b5 (lags 244-344)", "b7 (lags 724-1024)",
                         "hollow: not within the 30k-step budget"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("E2, m = 4: when each run first passes 50 % validation accuracy on b5 and on b7",
                 x=0.01, ha="left", fontsize=9)
    fig.subplots_adjust(top=0.82, bottom=0.24, wspace=0.08)
    fig.savefig(OUT / "f9_m4_b5_b7_learn_step.png")
    plt.close(fig)
    paper_f9(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT),
                    help="output folder (default: results/final/exploratory)")
    OUT = Path(ap.parse_args().out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    r1 = item1()
    m2, m4 = item2()
    f9_rows = f9()
    for G in (1, 8, 32):
        sub = [r for r in r1 if r["G"] == G]
        print(f"E1 b7 G={G}: test b7 >= 0.5 in {sum(r['test_b7'] >= 0.5 for r in sub)}/8; "
              f"L1 groups hl>=724 median {np.median([r['L1_frac_hl_ge_724'] for r in sub]):.2f}")
    print(f"E2 m=2: b7 learned (test >= 0.5) {sum(r['test_b7'] >= 0.5 for r in m2)}/48, "
          f"left chance {sum(r['b7_steps_to_leave_chance'] is not None for r in m2)}/48")
    both = [r for r in m4 if r["leave_chance_b5"] and r["leave_chance_b7"]]
    print(f"E2 m=4: b7 after b5 in {sum(r['leave_chance_b7'] > r['leave_chance_b5'] for r in both)}"
          f"/{len(both)}; b7 learned without b5 {sum(r['test_b7'] >= .5 and r['test_b5'] < .5 for r in m4)}/48")
    b5 = [r for r in f9_rows if r["step_b5_gt50"] is not None]
    b57 = [r for r in b5 if r["step_b7_gt50"] is not None]
    print(f"F9 (E2 m=4, > 50 % val acc): b5 reached in {len(b5)}/48, b7 in "
          f"{sum(r['step_b7_gt50'] is not None for r in f9_rows)}/48, both in {len(b57)}; "
          f"b5 first in {sum(r['step_b5_gt50'] < r['step_b7_gt50'] for r in b57)}/{len(b57)}, "
          f"median gap {int(np.median([r['step_b7_gt50'] - r['step_b5_gt50'] for r in b57]))}"
          " steps; b7 without b5: "
          f"{sum(r['step_b7_gt50'] is not None and r['step_b5_gt50'] is None for r in f9_rows)}")
