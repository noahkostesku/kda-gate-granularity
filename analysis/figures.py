"""
Draw the paper's five result figures and write h4_gmm.json, run through analysis/reproduce.py
All tests and verdicts come from stats.R, this script only draws
"""

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # draw to files without a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CHANCE = 1 / 256    # accuracy of guessing among 256 possible values
SUCCESS_ACC = 0.90  # a run succeeds at 90 % macro accuracy or more
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # series colours in one fixed order
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"  # text, axis and grid colours, the same as in paper.mplstyle
ABLATION = [("long", "longest 20 %"), ("random", "random 20 %"), ("short", "shortest 20 %")]  # the H5 conditions and their labels
BAND_COLOUR = {0: SLOTS[0], 7: SLOTS[6]}  # one colour per E1 band
PCT = 100                   # accuracies are plotted in per cent
COL_W, FULL_W = 3.5, 7.16   # printed widths in inches, one IEEE column and the full text width

matplotlib.font_manager.fontManager.addfont(Path(__file__).with_name("fonts") / "Inter-Regular.ttf")  # the typeface paper.mplstyle names
plt.style.use(Path(__file__).with_name("paper.mplstyle"))  # the paper's figure style, shared by every figure script


def load_runs(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read runs.csv as one row per run and band, and as one row per run with macro accuracy and success"""

    long = pd.read_csv(path)
    long["failed"] = long["failed"].astype(str).str.lower() == "true"
    long["acc"] = long["test_acc"].fillna(CHANCE)  # a missing accuracy counts as chance
    keys = ["run_id", "exp", "H", "d_k", "G", "m", "mixture", "key_cue", "seed", "lr", "steps", "failed", "gpu"]  # gpu is constant per run_id, carried for the DEV-16 control legend
    runs = long.groupby(keys, dropna=False).agg(acc=("acc", "mean"), bands=("band_id", lambda b: "-".join(map(str, sorted(b))))).reset_index()
    runs["success"] = (~runs["failed"]) & (runs["acc"] >= SUCCESS_ACC)
    return long, runs


def mean_ci(x):
    """Mean and half-width of a 95 % normal interval, for error bars only"""

    x = np.asarray(x, dtype=float)
    return x.mean(), (1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def log2_axis(ax, levels, label="Gates per head, G"):
    """Log-2 x axis with a tick at each level, and the axis label unless label is None"""

    ax.set_xscale("log", base=2)
    ax.set_xticks(levels)
    ax.set_xticklabels([str(int(g)) for g in levels])
    ax.minorticks_off()
    if label:
        ax.set_xlabel(label)


def seed_points(ax, x, y, color):
    """Faint per-run points behind a mean line, jittered sideways on the log x axis"""

    jitter = np.exp(np.random.default_rng(0).uniform(-0.06, 0.06, len(x)))
    ax.scatter(np.asarray(x) * jitter, y, s=5, color=color, alpha=0.35, linewidths=0, zorder=2)


def pct_axis(ax):
    """Accuracy axis in per cent from 0 to 100, a tick every 20 points"""

    ax.set_ylim(-2, 102)
    ax.set_yticks(range(0, 101, 20))


def panel_label(ax, text):
    """Panel label such as (a) above the top left corner"""

    ax.set_title(text, loc="left")


def legend_above(fig, handles=None, labels=None, ncol=None):
    """One legend in a row above the panels, taken from the first panel unless handles are given"""

    if handles is None:
        handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol or len(handles))


def save(fig, out: Path, name: str):
    """Save the figure as <name>.png and close it"""

    fig.canvas.draw()  # one draw first settles the layout, which keeps the figures as published
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print(f"  {name}")


# E1
def fig_e1(runs, out):
    """Accuracy against G for bands b0 and b7 (E1, H1)"""

    e1 = runs[runs.exp == "E1"]
    levels = sorted(e1.G.unique())
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    for b in sorted(e1.bands.unique(), key=int):
        d = e1[e1.bands == b]
        colour = BAND_COLOUR[int(b)]
        stats = [mean_ci(PCT * d[d.G == g].acc) for g in levels]
        seed_points(ax, d.G, PCT * d.acc, colour)
        ax.errorbar(levels, [s[0] for s in stats], yerr=[s[1] for s in stats], color=colour, marker="o", capsize=2, label=f"b{b}", zorder=3)
    log2_axis(ax, levels)
    ax.set_ylabel("Test accuracy (%)")
    pct_axis(ax)
    legend_above(fig)
    save(fig, out, "e1_acc_vs_G")


# E2 headline
def ctrl_legend_label(ctrl):
    """DEV-16: between-sequence control legend, built from the plotted rows, naming the seeds per GPU type (e.g. "seeds 0-7, H100" or "seeds 0-3 H100, seeds 4-7 A100")"""

    m = int(ctrl.m.iloc[0])

    def short_gpu(name):
        for tag in ("H100", "A100"):
            if tag in str(name):
                return tag
        return str(name)

    def seed_ranges(seeds):
        seeds = sorted({int(s) for s in seeds})
        parts, i = [], 0
        while i < len(seeds):
            j = i
            while j + 1 < len(seeds) and seeds[j + 1] == seeds[j] + 1:
                j += 1
            parts.append(f"{seeds[i]}–{seeds[j]}" if j > i else f"{seeds[i]}")
            i = j + 1
        return ", ".join(parts)

    tags = ctrl.gpu.map(short_gpu)
    order = ctrl.assign(_t=tags).groupby("_t").seed.min().sort_values().index  # GPU types by lowest seed
    groups = {t: seed_ranges(ctrl.seed[tags == t]) for t in order}
    if len(groups) == 1:
        (tag, rng), = groups.items()
        body = f"seeds {rng}, {tag}"
    else:
        body = ", ".join(f"seeds {rng} {tag}" for tag, rng in groups.items())
    return f"Between-sequence control (m = {m}; {body})"


def fig_e2(runs, stats, out):
    """Accuracy and success rate against G for each m, G* starred, the H2b runs overlaid (H2a, H2b)"""

    e2 = runs[(runs.exp == "E2") & (runs.H == 1) & (runs.mixture == "within")]
    ctrl = runs[runs.exp == "E2ctrl"]  # all three registered cells, G in {1, 4, 32} (DEV-11)
    ctrl = ctrl[ctrl.seed.isin(stats["dev15"]["h2b"]["seeds"])]  # the seeds H2b used
    gstar = {int(r["m"]): r["G_star"] for r in stats["G_star"]["table"]}  # G* for each m
    levels = sorted(e2.G.unique())
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.95), sharex=True)
    for ax, outcome, ylab, tag in zip(axes, ["acc", "success"], ["Macro test accuracy (%)", "Success rate (%)"], "ab"):
        for i, m in enumerate(sorted(e2.m.unique())):
            d = e2[e2.m == m]
            means = [PCT * d[d.G == g][outcome].mean() for g in levels]
            ax.plot(levels, means, color=SLOTS[i], marker="o", label=f"m = {m}", zorder=3)
            if outcome == "acc":
                seed_points(ax, d.G, PCT * d.acc, SLOTS[i])
            g = gstar[m]
            ax.scatter([g], [PCT * d[d.G == g][outcome].mean()], s=55, marker="*", color=SLOTS[i], edgecolors=INK, linewidths=0.5, zorder=4)
        cl = sorted(ctrl.G.unique())
        ax.plot(cl, [PCT * ctrl[ctrl.G == g][outcome].mean() for g in cl], color=MUTED, ls="none", marker="s", label=ctrl_legend_label(ctrl), zorder=3)
        log2_axis(ax, levels)
        ax.set_ylabel(ylab)
        pct_axis(ax)
        panel_label(ax, f"({tag})")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls="", marker="*", ms=7, mfc="white", mec=INK, mew=0.5))  # legend entry for the stars
    labels.append("G*")
    legend_above(fig, handles, labels)
    save(fig, out, "e2_headline")


# E3
def fig_e3(runs, stats, out):
    """Accuracy against H*G for one and four heads on the seeds H3 used (H3)"""
    seeds = stats["dev15"]["h3"]["seeds"]
    e3 = runs[(runs.exp == "E3") & runs.seed.isin(seeds)]
    h1 = runs[(runs.exp == "E2") & (runs.H == 1) & (runs.mixture == "within") & runs.seed.isin(seeds)]
    ms = sorted(e3.m.unique())
    h1 = h1[h1.m.isin(ms)]
    fig, axes = plt.subplots(1, len(ms), figsize=(FULL_W, 1.8), sharey=True, squeeze=False)
    for j, (ax, m) in enumerate(zip(axes[0], ms)):
        for i, (h, d) in enumerate([(1, h1[h1.m == m]), (4, e3[e3.m == m])]):
            d = d.assign(HG=d.H * d.G)
            hg = sorted(d.HG.unique())
            st = [mean_ci(PCT * d[d.HG == x].acc) for x in hg]
            seed_points(ax, d.HG, PCT * d.acc, SLOTS[i])
            ax.errorbar(hg, [s[0] for s in st], yerr=[s[1] for s in st], color=SLOTS[i], marker="o",
                        capsize=2, label=f"H = {h}", zorder=3)
        matched = sorted(set(e3.H * e3.G))
        for x in matched:
            ax.axvline(x, color=GRID, lw=5, zorder=0)  # grey band at each H*G both layouts share
        log2_axis(ax, sorted(set(h1.G * h1.H) | set(matched)), None)
        panel_label(ax, f"({chr(97 + j)}) m = {m}, H100")
        pct_axis(ax)
    axes[0][0].set_ylabel("Macro test accuracy (%)")
    fig.supxlabel("Decay rates per layer, H·G")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=GRID, lw=5))
    labels.append("matched H·G")
    legend_above(fig, handles, labels)
    save(fig, out, "e3_acc_vs_HG")


# ---- H4
def bic_gmm(x, kmax=10, seed=0):
    """Number of components and sorted centres of the best 1-D Gaussian mixture by BIC, k from 1 to kmax"""

    from sklearn.mixture import GaussianMixture
    x = np.asarray(x).reshape(-1, 1)
    fits = [GaussianMixture(k, random_state=seed, n_init=3).fit(x) for k in range(1, min(kmax, len(np.unique(x))) + 1)]
    best = min(fits, key=lambda f: f.bic(x))
    return best.n_components, np.sort(best.means_.ravel())


def fig_h4(long, runs, gates_dir, out):
    """Learned half-lives of the largest-G E2 runs with mixture fits, and h4_gmm.json (H4, exploratory)"""

    e2 = runs[(runs.exp == "E2") & (runs.H == 1) & (runs.mixture == "within")]
    gmax = e2.G.max()
    sel = e2[e2.G == gmax]
    files = {p.stem: p for p in gates_dir.rglob("*.npz")}  # gate file of each run, by run id
    hl = {}  # log half-lives of each run's gate groups
    for rid in sel.run_id:
        if rid in files:
            h = np.asarray(np.load(files[rid])["group_half_life"], dtype=float).ravel()
            hl[rid] = np.log(h[np.isfinite(h) & (h > 0)])  # drops infinite or zero half-lives
    ms = sorted(sel[sel.run_id.isin(hl)].m.unique())
    band_lags = long.drop_duplicates("band_id").set_index("band_id")[["lag_lo", "lag_hi"]]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 3.1), sharex=True, squeeze=False)  # one panel per m, two across
    report = {"tier": "exploratory", "G": int(gmax), "rule": "BIC-selected k (1..10) within ±1 of m", "per_m": {}}
    
    for j, (ax, m) in enumerate(zip(axes.ravel(), ms)):
        ids = sel[(sel.m == m) & sel.run_id.isin(hl)].run_id
        pooled = np.concatenate([hl[r] for r in ids])
        per_run = {r: int(bic_gmm(hl[r])[0]) for r in ids}
        k, centres = bic_gmm(pooled)
        bands = sorted(int(b) for b in long[long.run_id.isin(ids)].band_id.unique())
        # DEV-18, at m = 8 neighbouring bands are too close to label each, so every second one is labelled counting in from both ends
        crowded = any(b + 1 in bands for b in bands)
        
        for i, b in enumerate(bands):
            lo, hi = band_lags.loc[b]
            ax.axvspan(np.log(lo), np.log(hi), color=GRID, zorder=0)
            if crowded and min(i, len(bands) - 1 - i) % 2:
                continue
            ax.text(np.log(np.sqrt(lo * hi)), 0.97, f"b{b}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5, color=MUTED, zorder=4)
        ax.hist(pooled, bins=40, color=SLOTS[0], alpha=0.85, zorder=2)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)  # headroom for the band labels
        
        for c in centres:
            ax.axvline(c, color=SLOTS[1], lw=1.2, zorder=3)
        within = np.mean([abs(v - m) <= 1 for v in per_run.values()])  # share of runs whose k is within 1 of m
        panel_label(ax, f"({chr(97 + j)}) m = {m}, pooled k = {k}")
        report["per_m"][str(m)] = {"pooled_k": int(k), "pooled_centres_tokens": np.exp(centres).tolist(), "per_run_k": per_run, "frac_runs_k_within_1_of_m": float(within)}
    
    for ax in axes[:, 0]:
        ax.set_ylabel("Gate groups")
    # DEV-18, ticks 8x apart over the lag bands so the labels do not overlap, then every second decade
    lo, hi = axes[0, 0].get_xlim()
    ticks = [t for t in (1, 16, 128, 1024, 10**4, 10**6, 10**8) if lo <= np.log(t) <= hi]
    axes[0, 0].set_xticks(np.log(ticks))
    axes[0, 0].set_xticklabels([str(t) if t <= 1024 else f"$10^{{{len(str(t)) - 1}}}$" for t in ticks])
    fig.supxlabel("Learned half-life (tokens, log scale)")
    legend_above(fig, [plt.Rectangle((0, 0), 1, 1, color=SLOTS[0], alpha=0.85), plt.Rectangle((0, 0), 1, 1, color=GRID), plt.Line2D([], [], color=SLOTS[1], lw=1.2)], ["gate groups", "lag bands", "mixture centres"])
    save(fig, out, "h4_half_lives")
    (out.parent / "h4_gmm.json").write_text(json.dumps(report, indent=2) + "\n")


# H5
def fig_h5(runs, ablation_path, out):
    """Accuracy drop by band for each ablation condition (H5)"""

    ab = pd.read_csv(ablation_path).merge(runs[["run_id", "m", "G"]], on="run_id", how="left")
    ab["drop"] = ab.acc_baseline - ab.acc_ablated
    ms = sorted(ab.m.dropna().unique())
    # one panel per m, as wide as its number of bands, so every bar has the same width
    fig, axes = plt.subplots(1, len(ms), figsize=(COL_W, 2.0), sharey=True, squeeze=False, gridspec_kw={"width_ratios": [ab[ab.m == m].band_id.nunique() for m in ms]})
    width = 0.27

    for j, (ax, m) in enumerate(zip(axes[0], ms)):
        d = ab[ab.m == m]
        bands = sorted(d.band_id.unique())
        x = np.arange(len(bands))

        for i, (cond, label) in enumerate(ABLATION):
            st = [mean_ci(PCT * d[(d.condition == cond) & (d.band_id == b)]["drop"]) for b in bands]
            ax.bar(x + (i - 1) * width, [s[0] for s in st], width * 0.92, yerr=[s[1] for s in st], color=SLOTS[i], capsize=1, label=label, error_kw={"lw": 0.6, "ecolor": INK})
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"b{b}" for b in bands])
        ax.grid(axis="x", visible=False)
        panel_label(ax, f"({chr(97 + j)}) m = {int(m)}")
    axes[0][0].set_ylabel("Accuracy drop (points)")
    fig.supxlabel("Lag band")
    legend_above(fig)
    save(fig, out, "h5_ablation")


def main():
    """Load the inputs and draw every figure"""
    
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="results/final/runs.csv")
    p.add_argument("--ablation", default="results/final/ablation.csv")
    p.add_argument("--gates", default="results/gates")
    p.add_argument("--stats", default="analysis/out")  # the folder with stats.R's results.json
    p.add_argument("--out", default=None)  # defaults to <stats>/figures
    a = p.parse_args()
    out = Path(a.out or Path(a.stats) / "figures")
    out.mkdir(parents=True, exist_ok=True)
    stats = json.loads((Path(a.stats) / "results.json").read_text())
    long, runs = load_runs(Path(a.runs))
    print(f"{runs.run_id.nunique()} runs -> {out}")
    fig_e1(runs, out)
    fig_e2(runs, stats, out)
    fig_e3(runs, stats, out)
    fig_h4(long, runs, Path(a.gates), out)
    fig_h5(runs, Path(a.ablation), out)


if __name__ == "__main__":
    main()
