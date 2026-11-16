"""The planned figures, from runs.csv, ablation.csv, gates/*.npz and stats.R's results.json.

    python analysis/figures.py [--runs results/runs.csv] [--ablation results/ablation.csv]
                               [--gates results/gates] [--stats analysis/out]
                               [--out analysis/out/figures]

This script only draws. Every test and verdict is computed by analysis/stats.R; the figures read
its results.json for the G* marks and for which runs H2b and H3 used. analysis/reproduce.py runs
both scripts in order.

Figures (each is skipped with a message when its inputs are absent):
  e1_acc_vs_G     accuracy vs G per band (E1)
  e2_headline     accuracy and success rate vs G per m, G* marked, E2-ctrl overlaid (E2, E2-ctrl)
  e3_acc_vs_HG    accuracy vs H*G for H=1 and H=4 (E3)
  h4_half_lives   histograms of the learned half-lives (log scale) of the Gmax runs, with the
                  centres of a fitted Gaussian mixture model (GMM) and the lag bands (H4,
                  exploratory); also writes h4_gmm.json: the number of mixture components k
                  chosen by BIC (k = 1..10, sklearn GaussianMixture), per run and pooled
  h5_ablation     accuracy drop by band for the long / random / short ablation (H5)
  ttl_curves      fraction of runs that left chance vs training step, per band and G (exploratory)

Which runs the E3 figure and the E2-ctrl overlay show:
  DEV-14  exactly the data of H3 and H2b: E3a100 vs E2a100 (A100), and E2-ctrl G {1, 32} from
          seeds 0-3 (H100) + E2ctrla100 seeds 4-7 (A100), limited to the seeds stats.R used
          (results.json dev14) when it is there.
  DEV-15  with a dev15 record in results.json they show the primary data of H3 and H2b instead
          (H100: E3 vs E2, E2-ctrl seeds 0-7), and the E3 figure is skipped when H3 was not
          evaluated.
  DEV-16  the E2-ctrl overlay's legend is built from the plotted runs (seeds per GPU type).

Run accuracy = macro accuracy (mean test_acc over the run's bands); failed runs are kept.

Presentation (DEV-18): the paper's five figures are drawn at their printed size (one IEEE column,
3.5 in, or the full text width, 7.16 in) with 8 pt text, so the paper includes them unscaled.
Accuracies are plotted in per cent. There is no title inside a figure, one legend above the
panels, and panel labels (a), (b). ttl_curves is not in the paper and only takes the text sizes.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHANCE = 1 / 256     # accuracy of guessing: 256 possible values
SUCCESS_ACC = 0.90   # a run is a success at macro accuracy >= 90 % (prereg.md section 3)
# series colours in a fixed order (one categorical palette for every figure); never cycled
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ABLATION = [("long", "longest 20 %"), ("random", "random 20 %"), ("short", "shortest 20 %")]
# one colour per lag band, the same in every figure of the paper
BAND_COLOUR = {0: SLOTS[0], 2: SLOTS[1], 5: SLOTS[2], 7: SLOTS[6]}
PCT = 100                   # accuracies are plotted in per cent, as the text and tables give them
COL_W, FULL_W = 3.5, 7.16   # printed widths in inches: one IEEE column, the full text width

# Presentation (DEV-18). Every figure is drawn at its printed size with 8 pt text, so the paper
# includes it unscaled. No titles inside the figures (the captions carry them), one legend above
# the panels, panel labels (a), (b). The same style block is in exploratory/diagnostics.py (paper
# figures) and method_figures.py.
plt.rcParams.update({
    "figure.dpi": 150, "figure.constrained_layout.use": True, "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "figure.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.title_fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.4,
    "legend.handletextpad": 0.5, "legend.borderaxespad": 0.1,
})


def load_runs(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """runs.csv as (run x band rows, one row per run with macro acc and success)."""
    long = pd.read_csv(path)
    long["failed"] = long["failed"].astype(str).str.lower() == "true"
    long["acc"] = long["test_acc"].fillna(CHANCE)
    keys = ["run_id", "exp", "H", "d_k", "G", "m", "mixture", "key_cue", "seed", "lr", "steps", "failed",
            "gpu"]  # gpu: one per run, so it adds a column without changing the rows (DEV-16 legend)
    runs = long.groupby(keys, dropna=False).agg(
        acc=("acc", "mean"), bands=("band_id", lambda b: "-".join(map(str, sorted(b))))).reset_index()
    runs["success"] = (~runs["failed"]) & (runs["acc"] >= SUCCESS_ACC)
    return long, runs


def mean_ci(x):
    """Mean and the half-width of a 95 % interval, 1.96 standard errors (normal approximation).

    For display only: the error bars are not the tests, which are in stats.R.
    """
    x = np.asarray(x, dtype=float)
    return x.mean(), (1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def log2_axis(ax, levels, label="Gates per head, G"):
    """Log-2 x axis with a tick at each level; label=None leaves the axis label to the figure."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(levels)
    ax.set_xticklabels([str(int(g)) for g in levels])
    ax.minorticks_off()
    if label:
        ax.set_xlabel(label)


def seed_points(ax, x, y, color):
    """Faint per-run points behind a mean line, jittered on the log x axis."""
    jitter = np.exp(np.random.default_rng(0).uniform(-0.06, 0.06, len(x)))
    ax.scatter(np.asarray(x) * jitter, y, s=5, color=color, alpha=0.35, linewidths=0, zorder=2)


def pct_axis(ax):
    """An accuracy axis in per cent: 0 to 100 with a little margin, a tick every 20 points."""
    ax.set_ylim(-2, 102)
    ax.set_yticks(range(0, 101, 20))


def panel_label(ax, text):
    """A panel label such as '(a) m = 4', above the top left corner of a panel."""
    ax.set_title(text, loc="left")


def legend_above(fig, handles=None, labels=None, ncol=None):
    """The figure's one legend, in a row above the panels, where it cannot cover data. Without
    handles it takes the first panel's."""
    if handles is None:
        handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=ncol or len(handles))


def save(fig, out: Path, name: str):
    """Save as <name>.png and .pdf, then close."""
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print(f"  {name}")


def skip(name, why):
    """Report a figure skipped for missing inputs."""
    print(f"  {name}: skipped ({why})")


# ------------------------------------------------------------------ E1
def fig_e1(runs, out):
    """e1_acc_vs_G: accuracy vs G per band (E1, H1)."""
    e1 = runs[runs.exp == "E1"]
    if e1.empty:
        return skip("e1_acc_vs_G", "no E1 runs")
    bands = sorted(e1.bands.unique(), key=lambda b: int(b.split("-")[0]))
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    levels = sorted(e1.G.unique())
    for i, b in enumerate(bands):
        d = e1[e1.bands == b]
        colour = BAND_COLOUR.get(int(b), SLOTS[i]) if b.isdigit() else SLOTS[i]
        stats = [mean_ci(PCT * d[d.G == g].acc) for g in levels]
        seed_points(ax, d.G, PCT * d.acc, colour)
        ax.errorbar(levels, [s[0] for s in stats], yerr=[s[1] for s in stats], color=colour,
                    marker="o", capsize=2, label=f"b{b}", zorder=3)
    log2_axis(ax, levels)
    ax.set_ylabel("Test accuracy (%)")
    pct_axis(ax)
    legend_above(fig)
    save(fig, out, "e1_acc_vs_G")


# ------------------------------------------------------------------ E2 headline
def dev14_seeds(stats, key):
    """Seeds stats.R used for H2b or H3 (DEV-14), or None without results.json."""
    if not stats or "dev14" not in stats:
        return None
    seeds = stats["dev14"][key]
    return set(seeds if isinstance(seeds, list) else [seeds])


def dev15_primary(stats, h):
    """DEV-15: (primary hardware, seeds) of H2b or H3 from results.json, or (None, None) without
    it."""
    if not stats or "dev15" not in stats:
        return None, None
    d = stats["dev15"][h]
    seeds = d.get("seeds") or []
    return d["primary"], set(seeds if isinstance(seeds, list) else [seeds])


def h2b_runs(runs, stats):
    """The H2b data (DEV-14): G = 1 and G = 32 from E2ctrl seeds 0-3 (H100) and E2ctrla100 seeds
    4-7 (A100), limited to the seeds H2b used."""
    primary, seeds15 = dev15_primary(stats, "h2b")
    if primary == "h100":  # DEV-15: the 8 H100 seed pairs
        ctrl = runs[(runs.exp == "E2ctrl") & runs.G.isin([1, 32])]
        return ctrl[ctrl.seed.isin(seeds15)]
    if primary == "none":
        return runs.iloc[0:0]
    ctrl = pd.concat([runs[(runs.exp == "E2ctrl") & (runs.seed <= 3)],
                      runs[(runs.exp == "E2ctrla100") & (runs.seed >= 4)]])
    ctrl = ctrl[ctrl.G.isin([1, 32])]
    seeds = dev14_seeds(stats, "h2b_seeds")
    return ctrl if seeds is None else ctrl[ctrl.seed.isin(seeds)]


def gpu_short(name) -> str:
    """'NVIDIA H100 80GB HBM3' -> 'H100', 'NVIDIA A100-SXM4-40GB' -> 'A100'; other names
    unchanged."""
    for k in ("H100", "A100"):
        if k in str(name):
            return k
    return str(name)


def seed_span(seeds) -> str:
    """[0, 1, 2, 3, 6] -> 's0-3,6': consecutive seeds as ranges."""
    seeds, parts = sorted(int(x) for x in set(seeds)), []
    for x in seeds:
        if parts and x == parts[-1][1] + 1:
            parts[-1][1] = x
        else:
            parts.append([x, x])
    return "s" + ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in parts)


def ctrl_label(ctrl) -> str:
    """DEV-16: the E2-ctrl legend from the plotted runs, listing the seeds on each GPU type."""
    hw = ctrl.assign(hw=ctrl.gpu.map(gpu_short))
    groups = sorted(hw.groupby("hw"), key=lambda kv: kv[1].seed.min())
    return "E2-ctrl, H2b data (m = 4; " + "; ".join(
        f"{seed_span(d.seed)} {name}" for name, d in groups) + ")"


def fig_e2(runs, stats, out):
    """e2_headline: accuracy and success rate vs G per m, G* marked, E2-ctrl overlaid (H2a,
    H2b)."""
    e2 = runs[(runs.exp == "E2") & (runs.H == 1) & (runs.mixture == "within")]
    if e2.empty:
        return skip("e2_headline", "no E2 runs")
    ctrl = h2b_runs(runs, stats)
    label = ctrl_label(ctrl) if not ctrl.empty else None
    gstar = {}
    if stats and stats.get("G_star"):
        gstar = {int(r["m"]): r for r in stats["G_star"]["table"]}
    levels = sorted(e2.G.unique())
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.95), sharex=True)
    for ax, outcome, ylab, tag in zip(axes, ["acc", "success"],
                                      ["Macro test accuracy (%)", "Success rate (%)"], "ab"):
        for i, m in enumerate(sorted(e2.m.unique())):
            d = e2[e2.m == m]
            means = [PCT * d[d.G == g][outcome].mean() for g in levels]
            ax.plot(levels, means, color=SLOTS[i], marker="o", label=f"m = {m}", zorder=3)
            if outcome == "acc":
                seed_points(ax, d.G, PCT * d.acc, SLOTS[i])
            if m in gstar:
                g = gstar[m]["G_star"]
                y = PCT * d[d.G == g][outcome].mean()
                ax.scatter([g], [y], s=55, marker="*", color=SLOTS[i], edgecolors=INK,
                           linewidths=0.5, zorder=4)
        if not ctrl.empty:
            cl = sorted(ctrl.G.unique())
            ax.plot(cl, [PCT * ctrl[ctrl.G == g][outcome].mean() for g in cl], color=MUTED, ls="--",
                    marker="s", label=label, zorder=3)
        log2_axis(ax, levels)
        ax.set_ylabel(ylab)
        pct_axis(ax)
        panel_label(ax, f"({tag})")
    handles, labels = axes[0].get_legend_handles_labels()
    if gstar:  # the stars: the G* of each m (their bootstrap intervals are in results.json)
        handles.append(plt.Line2D([], [], ls="", marker="*", ms=7, mfc="white", mec=INK, mew=0.5))
        labels.append("G*")
    legend_above(fig, handles, labels)
    save(fig, out, "e2_headline")


# ------------------------------------------------------------------ E3
def fig_e3(runs, stats, out):
    """e3_acc_vs_HG: accuracy vs H*G for H = 1 and H = 4 (H3; DEV-14: E3a100 vs E2a100, A100)."""
    primary, seeds15 = dev15_primary(stats, "h3")
    if primary == "none":
        return skip("e3_acc_vs_HG", "H3 not evaluated (DEV-15)")
    hw, e3x, h1x = ("H100", "E3", "E2") if primary == "h100" else ("A100", "E3a100", "E2a100")
    e3 = runs[runs.exp == e3x]
    h1 = runs[(runs.exp == h1x) & (runs.H == 1) & (runs.mixture == "within")]
    seeds = seeds15 if primary else dev14_seeds(stats, "h3_seeds")
    if seeds is not None:
        e3, h1 = e3[e3.seed.isin(seeds)], h1[h1.seed.isin(seeds)]
    if e3.empty:
        return skip("e3_acc_vs_HG", "no E3a100 runs in H3 (DEV-14)")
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
            ax.axvline(x, color=GRID, lw=5, zorder=0)
        log2_axis(ax, sorted(set(h1.G * h1.H) | set(matched)), None)
        panel_label(ax, f"({chr(97 + j)}) m = {m}, {hw}")
        pct_axis(ax)
    axes[0][0].set_ylabel("Macro test accuracy (%)")
    fig.supxlabel("Decay rates per layer, H·G")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=GRID, lw=5))
    labels.append("matched H·G")
    legend_above(fig, handles, labels)
    save(fig, out, "e3_acc_vs_HG")


# ------------------------------------------------------------------ H4
def bic_gmm(x, kmax=10, seed=0):
    """(k, sorted centres) of the BIC-best 1-D Gaussian mixture, k = 1..kmax (H4).

    A Gaussian mixture with k components describes the data as k overlapping bell curves; BIC
    picks the k that fits well without using more components than the data support.
    """
    from sklearn.mixture import GaussianMixture
    x = np.asarray(x).reshape(-1, 1)
    fits = [GaussianMixture(k, random_state=seed, n_init=3).fit(x)
            for k in range(1, min(kmax, len(np.unique(x))) + 1)]
    best = min(fits, key=lambda f: f.bic(x))
    return best.n_components, np.sort(best.means_.ravel())


def fig_h4(long, runs, gates_dir, out):
    """h4_half_lives + h4_gmm.json: half-lives of the Gmax E2 runs, GMM fits (H4, exploratory)."""
    e2 = runs[(runs.exp == "E2") & (runs.H == 1) & (runs.mixture == "within")]
    if e2.empty or gates_dir is None or not gates_dir.exists():
        return skip("h4_half_lives", "no E2 runs or no gates directory")
    gmax = e2.G.max()
    sel = e2[e2.G == gmax]
    files = {p.stem: p for p in gates_dir.rglob("*.npz")}
    hl = {}
    for rid in sel.run_id:
        if rid in files:
            z = np.load(files[rid])
            h = np.asarray(z["group_half_life"], dtype=float).ravel()
            hl[rid] = np.log(h[np.isfinite(h) & (h > 0)])
    if not hl:
        return skip("h4_half_lives", f"no gate files for the G={gmax} E2 runs")
    ms = sorted(sel[sel.run_id.isin(hl)].m.unique())
    band_lags = long.drop_duplicates("band_id").set_index("band_id")[["lag_lo", "lag_hi"]]
    ncol = min(2, len(ms))  # a grid of panels, two across the full width
    nrow = int(np.ceil(len(ms) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(FULL_W if ncol == 2 else COL_W, 1.3 * nrow + 0.5),
                             sharex=True, squeeze=False)
    report = {"tier": "exploratory", "G": int(gmax), "rule": "BIC-selected k (1..10) within ±1 of m",
              "per_m": {}}
    for j, (ax, m) in enumerate(zip(axes.ravel(), ms)):
        ids = sel[(sel.m == m) & sel.run_id.isin(hl)].run_id
        pooled = np.concatenate([hl[r] for r in ids])
        per_run = {r: int(bic_gmm(hl[r])[0]) for r in ids}
        k, centres = bic_gmm(pooled)
        bands = sorted(int(b) for b in long[long.run_id.isin(ids)].band_id.unique())
        # DEV-18: neighbouring bands (m = 8) are too close for a label each. Label every second
        # one, counting in from both ends, so that the first and the last band are always named.
        crowded = any(b + 1 in bands for b in bands)
        for i, b in enumerate(bands):
            lo, hi = band_lags.loc[b]
            ax.axvspan(np.log(lo), np.log(hi), color=GRID, zorder=0)
            if crowded and min(i, len(bands) - 1 - i) % 2:
                continue
            ax.text(np.log(np.sqrt(lo * hi)), 0.97, f"b{b}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=6.5, color=MUTED, zorder=4)
        ax.hist(pooled, bins=40, color=SLOTS[0], alpha=0.85, zorder=2)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)  # headroom for the band labels
        for c in centres:
            ax.axvline(c, color=SLOTS[1], lw=1.2, zorder=3)
        within = np.mean([abs(v - m) <= 1 for v in per_run.values()])
        panel_label(ax, f"({chr(97 + j)}) m = {m}, pooled k = {k}")
        report["per_m"][str(m)] = {"pooled_k": int(k), "pooled_centres_tokens": np.exp(centres).tolist(),
                                   "per_run_k": per_run, "frac_runs_k_within_1_of_m": float(within)}
    for ax in axes.ravel()[len(ms):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Gate groups")
    # DEV-18: ticks 8x apart over the lag bands (at 4x, 16 64 256 1024, the labels printed over
    # each other), then every second decade as far as the half-lives reach.
    lo, hi = axes[0, 0].get_xlim()
    ticks = [t for t in (1, 16, 128, 1024, 10**4, 10**6, 10**8) if lo <= np.log(t) <= hi]
    axes[0, 0].set_xticks(np.log(ticks))
    axes[0, 0].set_xticklabels([str(t) if t <= 1024 else f"$10^{{{len(str(t)) - 1}}}$" for t in ticks])
    fig.supxlabel("Learned half-life (tokens, log scale)")
    legend_above(fig, [plt.Rectangle((0, 0), 1, 1, color=SLOTS[0], alpha=0.85),
                       plt.Rectangle((0, 0), 1, 1, color=GRID),
                       plt.Line2D([], [], color=SLOTS[1], lw=1.2)],
                 ["gate groups", "lag bands", "mixture centres"])
    save(fig, out, "h4_half_lives")
    (out.parent / "h4_gmm.json").write_text(json.dumps(report, indent=2) + "\n")


# ------------------------------------------------------------------ H5
def fig_h5(runs, ablation_path, out):
    """h5_ablation: accuracy drop by band per ablation condition (H5)."""
    if ablation_path is None or not ablation_path.exists():
        return skip("h5_ablation", "no ablation.csv")
    ab = pd.read_csv(ablation_path).merge(runs[["run_id", "m", "G"]], on="run_id", how="left")
    ab["drop"] = ab.acc_baseline - ab.acc_ablated
    ms = sorted(ab.m.dropna().unique())
    # one panel per m, as wide as its number of bands, so that every bar has the same width
    fig, axes = plt.subplots(1, len(ms), figsize=(COL_W, 2.0), sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": [ab[ab.m == m].band_id.nunique() for m in ms]})
    width = 0.27
    for j, (ax, m) in enumerate(zip(axes[0], ms)):
        d = ab[ab.m == m]
        bands = sorted(d.band_id.unique())
        x = np.arange(len(bands))
        for i, (cond, label) in enumerate(ABLATION):
            st = [mean_ci(PCT * d[(d.condition == cond) & (d.band_id == b)]["drop"]) for b in bands]
            ax.bar(x + (i - 1) * width, [s[0] for s in st], width * 0.92, yerr=[s[1] for s in st],
                   color=SLOTS[i], capsize=1, label=label, error_kw={"lw": 0.6, "ecolor": INK})
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"b{b}" for b in bands])
        ax.grid(axis="x", visible=False)
        panel_label(ax, f"({chr(97 + j)}) m = {int(m)}")
    axes[0][0].set_ylabel("Accuracy drop (points)")
    fig.supxlabel("Lag band")
    legend_above(fig)
    save(fig, out, "h5_ablation")


# ------------------------------------------------------------------ time to learn
def fig_ttl(long, out):
    """ttl_curves: fraction of runs that left chance vs step, per band and G (exploratory)."""
    d = long[(long.exp == "E2") & (long.H == 1) & (long.mixture == "within")].copy()
    if d.empty:
        return skip("ttl_curves", "no E2 runs")
    d["learned"] = d.steps_to_leave_chance_band.notna()
    budget = int(d.steps.max())
    grid = np.linspace(0, budget, 301)
    bands = sorted(d.band_id.unique())
    levels = sorted(d.G.unique())
    ncol = min(4, len(bands))
    nrow = int(np.ceil(len(bands) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.3 * nrow), sharex=True, sharey=True,
                             squeeze=False)
    for ax, b in zip(axes.ravel(), bands):
        db = d[d.band_id == b]
        for i, g in enumerate(levels):
            t = db[db.G == g]
            times = t.steps_to_leave_chance_band[t.learned].to_numpy()
            # censoring only at the common budget, so Kaplan-Meier = empirical fraction learned
            frac = [(times <= s).sum() / len(t) for s in grid]
            ax.step(grid, frac, where="post", color=SLOTS[i], lw=1.5, label=f"G = {g}")
        ax.set_title(f"b{b} ({db.run_id.nunique()} runs, m pooled)")
        ax.set_ylim(-0.02, 1.02)
    for ax in axes.ravel()[len(bands):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("training step")
    for ax in axes[:, 0]:
        ax.set_ylabel("fraction left chance")
    axes[0][0].legend(fontsize=7)
    fig.suptitle(f"Exploratory: time to leave chance per band (censored at {budget})", x=0.02, ha="left")
    save(fig, out, "ttl_curves")


def main():
    """Parse the command line, load the inputs and draw every figure."""
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="results/runs.csv")
    p.add_argument("--ablation", default="results/ablation.csv")
    p.add_argument("--gates", default="results/gates")
    p.add_argument("--stats", default="analysis/out", help="directory with stats.R's results.json")
    p.add_argument("--out", default=None, help="default: <stats>/figures")
    a = p.parse_args()
    out = Path(a.out or Path(a.stats) / "figures")
    out.mkdir(parents=True, exist_ok=True)
    res = Path(a.stats) / "results.json"
    stats = json.loads(res.read_text()) if res.exists() else None
    if stats is None:
        print(f"  ({res} not found: no G* marks)")
    long, runs = load_runs(Path(a.runs))
    print(f"{runs.run_id.nunique()} runs -> {out}")
    fig_e1(runs, out)
    fig_e2(runs, stats, out)
    fig_e3(runs, stats, out)
    fig_h4(long, runs, Path(a.gates), out)
    fig_h5(runs, Path(a.ablation), out)
    fig_ttl(long, out)


if __name__ == "__main__":
    main()
