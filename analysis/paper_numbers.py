"""Write numbers.tex: every number the paper prints, as LaTeX \\newcommand macros.

    python analysis/reproduce.py                         # rebuilds it with every other output
    python analysis/paper_numbers.py --out numbers.tex   # this step alone, on the final inputs

The inputs default to results/final/. The script prints the path it wrote and the GPU-hours per
GPU type. \\FigDir and \\DiagDir are set to --figdir (default "figs", the paper's figure folder).
The paper takes from there <stats>/figures/{e1_acc_vs_G,e2_headline,h5_ablation,h4_half_lives,
ttl_curves}.pdf, <diagnostics>/{1c_e1_b7_longlived_vs_acc,f9_m4_b5_b7_learn_step,
a1_e1_b7_val_curves}.pdf, and analysis/method_figures.py's gate_dial.pdf and task.pdf.

Sources (read only):
  configs/base.yaml, configs/exp/*.yaml    design values and run counts (grid expansion)
  prereg.md                                the pre-registered E3 parameter estimate
  src/tasks.py, src/model.py, src/gates.py vocabulary, bands, gate init, ablation constants,
                                           exact parameter counts (needs torch)
  requirements-gpu.lock                    pinned GPU software versions
  <stats>/results.json, <stats>/tables/    stats.R output: tests, verdicts, G*, descriptives,
  <stats>/h4_gmm.json                      time-to-learn, H5 drops; figures.py's H4 GMM summary
  <runs>                                   runs.csv: pilot record, hardware, wall time, seed-paired
                                           differences (the uncued t interval needs scipy)
  <diagnostics>/*.csv                      post hoc exploratory diagnostics (Diag* and
                                           KernelCheck* macros only)

Rules:
  - A value that is missing, NaN or not computed renders as \\TBD (red [TBD] in the paper).
  - Hypotheses listed in --tbd render every one of their values as \\TBD, whatever the inputs
    contain (used for interim numbers, before H2b and H3 had run). The default forces none.
  - GPU-hours render as \\TBD until every run they cover is in runs.csv. \\GPUHoursHhundred is the
    registered grid on H100 (main grid on Fir + the DEV-15 tail on Nibi), \\GPUHoursAhundred the
    DEV-14 rescue grid on A100 (Narval). \\GPUHours is the H100 figure under its original name.
    The pilot and the H5 ablation are in none of them.
  - Macro names are letters only (digits spelled out): H1_b7 estimate -> \\HOneBSevenEst.
Constants that are rules rather than data (delta floor and factor, go/no-go bands, the theory's
illustration constants) are written below with the prereg.md / proposal section they come from.
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(os.path.abspath(__file__)).parents[1]
FINAL = ROOT / "results" / "final"

# Rules fixed before data (prereg.md section 6 and section 7 go/no-go); not data.
DELTA_FLOOR_PTS = 2.0
DELTA_FACTOR = 1.25
GONOGO_LO_PCT, GONOGO_HI_PCT = 50, 70
GONOGO_GAP_PTS = 5
# Theory illustration constants (proposal, "Theory": rho = 0.25, epsilon = 0.1, c = 4).
THEORY_RHO, THEORY_EPS, THEORY_C = 0.25, 0.1, 4.0
# Original design value replaced by DEV-11 (proposal, "Model": d_k = d_v = 64, G up to 64).
PLANNED_DK = 64
# Pre-declared thresholds (prereg.md section 3): success = macro acc >= 0.90, learned = >= 0.50.
LEARNED = 0.5
# DEV-14 rescue experiments (Narval A100), as named in runs.csv
RESCUE_EXPS = ("E3a100", "E2a100", "E2ctrla100")

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen"]
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy",
        8: "eighty", 9: "ninety"}


def num_word(n: int) -> str:
    """A number spelled out for a macro name: 7 -> 'seven', 32 -> 'thirtytwo',
    100 -> 'onezerozero'."""
    if n < 20:
        return WORDS[n]
    if n < 100:
        return TENS[n // 10] + (WORDS[n % 10] if n % 10 else "")
    return "".join(WORDS[int(c)] for c in str(n))


def mname(*parts) -> str:
    """Join parts into a LaTeX macro name: letters only, digits spelled out, each part capitalized.

    mname('H1', 'b7', 'Est') -> 'HOneBSevenEst'."""
    out = []
    for p in parts:
        s = re.sub(r"\d+", lambda m: num_word(int(m.group())).capitalize(), str(p))
        s = re.sub(r"[^A-Za-z]", "", s)
        out.append(s[:1].upper() + s[1:])
    return "".join(out)


class Macros:
    """The macros collected so far, in the order and under the section headers they were set."""

    def __init__(self):
        self.items: dict[str, str] = {}
        self.order: list[tuple[str, str]] = []  # (section header, name)
        self.section = ""

    def sec(self, title: str):
        """Start a new section; later macros are written under this header."""
        self.section = title

    def set(self, value, *parts):
        """Define macro \\<mname(parts)> as value; None renders as \\TBD. A name can be set once."""
        name = mname(*parts)
        if name in self.items:
            raise ValueError(f"duplicate macro \\{name}")
        self.items[name] = "\\TBD" if value is None else str(value)
        self.order.append((self.section, name))

    def write(self, path: Path, header: str):
        """Write numbers.tex: the header, then one \\newcommand per macro, grouped by section."""
        lines = [header, "\\providecommand{\\TBD}{\\textcolor{red}{[TBD]}}", ""]
        last = None
        for section, name in self.order:
            if section != last:
                lines += ["", f"% --- {section}"]
                last = section
            lines.append(f"\\newcommand{{\\{name}}}{{{self.items[name]}}}")
        path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- formatting
def bad(x) -> bool:
    """True for a missing value: None or NaN."""
    return x is None or (isinstance(x, float) and math.isnan(x))


def f(x, nd=1):
    """x with nd decimals, or None if it is missing."""
    return None if bad(x) else f"{x:.{nd}f}"


def sgn(x, nd=1):
    """Signed number; a value that rounds to zero prints unsigned."""
    if bad(x):
        return None
    s = f"{abs(x):.{nd}f}"
    if float(s) == 0:
        return s
    return ("\\ensuremath{+}" if x > 0 else "\\ensuremath{-}") + s


def pts(x, nd=1):
    """A proportion as percentage points with nd decimals: 0.874 -> '87.4'."""
    return None if bad(x) else f(100 * x, nd)


def spts(x, nd=1):
    """A proportion as signed percentage points: -0.011 -> '-1.1' (with a math minus)."""
    return None if bad(x) else sgn(100 * x, nd)


def pval(p):
    """A p-value with 3 decimals, or '<0.001'."""
    if bad(p):
        return None
    if p < 0.001:
        return "\\ensuremath{<}0.001"
    return f"{p:.3f}"


def psci(p):
    """A small p-value in scientific notation, two significant digits: 3.92e-05 -> 3.9 x 10^-5."""
    if bad(p):
        return None
    m, e = f"{p:.1e}".split("e")
    return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"


def intc(n):
    """A whole number with thousands separators: 30000 -> '30,000'."""
    return None if bad(n) else f"{int(round(n)):,}"


def num(x):
    """Plain number without trailing zeros (design values)."""
    if bad(x):
        return None
    if float(x) == int(x):
        return intc(x)
    return f"{x:g}"


def sci(x):
    """Scientific notation for LaTeX: 0.003 -> 3 x 10^-3."""
    m, e = f"{x:.0e}".split("e")
    return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"


def fl(x):
    """float(x), or NaN if x is empty or not a number (CSV cells)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------- inputs
def load_cfg(name):
    """configs/exp/<name>.yaml as a dict."""
    return yaml.safe_load((ROOT / "configs" / "exp" / f"{name}.yaml").read_text())


def grid_runs(cfg) -> int:
    """Number of runs an experiment config expands to: per grid block, the product of its
    axis lengths times its number of seeds."""
    n = 0
    for g in cfg["grid"]:
        k = 1
        for v in (g.get("axes") or {}).values():
            k *= len(v)
        n += k * len(g["seeds"])
    return n


def grid_axis(cfg, key):
    """Sorted distinct values of one grid axis (e.g. 'model.G') over all blocks of a config."""
    vals = []
    for g in cfg["grid"]:
        vals += (g.get("axes") or {}).get(key, [])
    return sorted(set(vals))


def read_csv(path: Path):
    """Rows of a CSV file as dicts of strings."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def t_interval(xs, level=0.95):
    """(mean, lower, upper) of the two-sided t interval for the mean of xs, the interval stats.R
    reports for paired differences; three Nones with fewer than two values. Needs scipy."""
    if len(xs) < 2:
        return None, None, None
    from scipy import stats as scipy_stats

    mean = statistics.mean(xs)
    half = (float(scipy_stats.t.ppf((1 + level) / 2, len(xs) - 1)) * statistics.stdev(xs)
            / math.sqrt(len(xs)))
    return mean, mean - half, mean + half


def half_life(bias):
    """(alpha, half-life in tokens) of a gate at its initial bias: alpha = exp(-softplus(bias))."""
    softplus = math.log1p(math.exp(bias))
    return math.exp(-softplus), math.log(2) / softplus


def param_counts():
    """Exact parameter counts of four model shapes, by building them (needs torch; CPU is
    enough)."""
    sys.path.insert(0, str(ROOT / "src"))
    from model import TinyLM

    def count(**kw):
        """Number of parameters of TinyLM(**kw)."""
        return sum(p.numel() for p in TinyLM(**kw).parameters())

    return {k: count(**kw) for k, kw in {
        "HoneGone": dict(n_heads=1, d_k=32, d_v=32, G=1),
        "HoneGmax": dict(n_heads=1, d_k=32, d_v=32, G=32),
        "EthreeGone": dict(n_heads=4, d_k=16, d_v=16, G=1),
        "EthreeGfour": dict(n_heads=4, d_k=16, d_v=16, G=4),
    }.items()}


def init_tensor_overlap(seed=0, **shape):
    """(number of parameter tensors, number identical at initialization) for G = 1 against
    G = d_k with the same seed, built as src/train.py builds a model (torch.manual_seed(seed),
    then the constructor). Needs torch."""
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    from model import TinyLM

    def build(G):
        """Named parameters of a freshly initialized model with G gates per head."""
        torch.manual_seed(seed)
        return dict(TinyLM(G=G, **shape).named_parameters())

    a, b = build(1), build(shape["d_k"])
    same = sum(1 for k in a if a[k].shape == b[k].shape and torch.equal(a[k], b[k]))
    return len(a), same


def main():
    """Read every source, set every macro, write numbers.tex."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default=str(FINAL / "analysis"),
                    help="directory with results.json, tables/ and h4_gmm.json")
    ap.add_argument("--runs", default=str(FINAL / "runs.csv"))
    ap.add_argument("--diagnostics", default=str(FINAL / "exploratory"),
                    help='exploratory diagnostics directory (analysis/exploratory/diagnostics.py '
                         'output), or "none"')
    ap.add_argument("--tbd", default="",
                    help="hypotheses whose values are forced to [TBD] (comma list, e.g. H2b,H3)")
    ap.add_argument("--out", default="numbers.tex",
                    help="where to write numbers.tex (default: ./numbers.tex; the path is printed)")
    ap.add_argument("--figdir", default="figs",
                    help='\\FigDir and \\DiagDir as the paper sees them (default: "figs")')
    a = ap.parse_args()

    stats = Path(a.stats)
    tbd = {h.strip() for h in a.tbd.split(",") if h.strip()}
    res = json.loads((stats / "results.json").read_text())
    meta = res["meta"]
    tests = {t["id"]: t for t in res["tests"]}
    M = Macros()

    # ------------------------------------------------------------ design (configs, src)
    M.sec("Design: configs/base.yaml and configs/exp/*.yaml")
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    e1, e2, e2c, e3, unc, e0 = (load_cfg(n) for n in ("e1", "e2", "e2ctrl", "e3", "uncued", "e0"))
    t, m_, tr, ev = base["task"], base["model"], base["train"], base["eval"]
    M.set(intc(t["seq_len"]), "SeqLen")
    M.set(intc(t["n_pairs"]), "LoadN")
    M.set(intc(m_["d_model"]), "DModel")
    M.set(intc(m_["head_dim"]), "Dk")
    M.set(intc(m_["n_heads"]), "HHeadline")
    M.set(intc(e3["model"]["n_heads"]), "HEthree")
    M.set(intc(e3["model"]["head_dim"]), "DkEthree")
    state_h1 = m_["n_heads"] * m_["head_dim"] ** 2
    state_e3 = e3["model"]["n_heads"] * e3["model"]["head_dim"] ** 2
    assert state_h1 == state_e3, "E3 state size differs from the headline"
    M.set(intc(state_h1), "StateSize")
    g2 = grid_axis(e2, "model.G")
    M.set(intc(max(g2)), "Gmax")
    M.set(intc(PLANNED_DK), "DkPlanned")
    M.set(", ".join(map(str, g2)), "GlevelsEtwo")
    M.set(", ".join(map(str, grid_axis(e1, "model.G"))), "GlevelsEone")
    M.set(", ".join(map(str, grid_axis(e2c, "model.G"))), "GlevelsEtwoctrl")
    g3 = grid_axis(e3, "model.G")
    M.set(", ".join(map(str, g3)), "GlevelsEthree")
    M.set(", ".join(str(e3["model"]["n_heads"] * g) for g in g3), "HGlevels")
    M.set(", ".join(map(str, grid_axis(unc, "model.G"))), "GlevelsUncued")
    M.set(intc(tr["steps"]), "Steps")
    M.set(sci(tr["lr"]), "LR")
    M.set(num(100 * tr["warmup_frac"]), "WarmupPct")
    M.set(num(100 * tr["min_lr_frac"]), "MinLRPct")
    M.set(intc(tr["batch_size"]), "BatchSize")
    M.set(num(tr["weight_decay"]), "WeightDecay")
    M.set(f(tr["grad_clip"]), "GradClip")
    M.set(intc(tr["eval_every"]), "EvalEvery")
    M.set(intc(tr["ckpt_every"]), "CkptEvery")
    M.set(intc(ev["val_size"]), "ValSize")
    M.set(intc(ev["test_size"]), "TestSize")
    M.set(intc(ev["gate_seqs"]), "GateSeqs")
    seeds = sorted(e2["grid"][0]["seeds"])
    M.set(intc(len(seeds)), "NSeeds")
    M.set(intc(max(seeds)), "SeedMax")
    M.set(intc(len(e0["grid"][0]["seeds"])), "NSeedsEzero")
    runs_n = {k: grid_runs(c) for k, c in
              {"Eone": e1, "Etwo": e2, "Etwoctrl": e2c, "Ethree": e3, "Uncued": unc,
               "Ezero": e0}.items()}
    for k, v in runs_n.items():
        M.set(intc(v), "Runs", k)
    M.set(intc(runs_n["Eone"] + runs_n["Etwo"] + runs_n["Etwoctrl"] + runs_n["Ethree"]),
          "RunsMain")
    h5_runs = 2 * 2 * len(seeds)  # E2 G in {16, 32} x m in {4, 8} x seeds (prereg.md section 2)
    M.set(intc(h5_runs), "RunsHfive")
    registered = sum(runs_n[k] for k in ("Eone", "Etwo", "Etwoctrl", "Ethree", "Uncued"))
    M.set(intc(registered), "RunsRegistered")
    # DEV-14 rescue grid (A100) and DEV-15 H100 tail: all of E3 + E2-ctrl G = Gmax at the
    # rescue seeds
    e3a, e2a, e2ca = (load_cfg(n) for n in ("e3a100", "e2a100", "e2ctrla100"))
    rescue = {"EthreeAhundred": grid_runs(e3a), "EtwoAhundred": grid_runs(e2a),
              "EtwoctrlAhundred": grid_runs(e2ca)}
    for k, v in rescue.items():
        M.set(intc(v), "Runs", k)
    M.set(intc(sum(rescue.values())), "RunsRescue")
    rseeds = sorted(e2ca["grid"][0]["seeds"])
    M.set(f"{min(rseeds)}--{max(rseeds)}", "RescueSeeds")
    M.set(f"{min(seeds)}--{min(rseeds) - 1}", "NonRescueSeeds")
    M.set(intc(runs_n["Ethree"] + len(rseeds)), "RunsTail")
    M.set(intc(res.get("dev14", {}).get("min_seeds")), "MinSeedsRule")
    M.set(intc(int(re.search(r"n_layers: int = (\d+)",
                             (ROOT / "src" / "model.py").read_text()).group(1))), "NLayers")
    src_train = (ROOT / "src" / "train.py").read_text()
    betas = re.search(r"^ADAM_BETAS\s*=\s*\(([^)]*)\)", src_train, re.M)
    M.set(f"({betas.group(1).strip()})" if betas else None, "AdamBetas")
    leave = re.search(r"^LEAVE_CHANCE_ACC\s*=\s*(\d+)\s*/\s*(\d+)", src_train, re.M)
    M.set(f"{leave.group(1)}/{leave.group(2)}" if leave else None, "LeaveChance")
    kmax = re.search(r"def bic_gmm\(x, kmax=(\d+)", (ROOT / "analysis" / "figures.py").read_text())
    M.set(intc(int(kmax.group(1))) if kmax else None, "GmmKmax")

    M.sec("Task, model and gates: src/tasks.py, src/model.py, src/gates.py")
    sys.path.insert(0, str(ROOT / "src"))
    import tasks  # noqa: E402  (numpy only)
    M.set(intc(tasks.VOCAB_SIZE), "VocabSize")
    M.set(intc(tasks.KEY_MAX - tasks.KEY_MIN + 1), "NKeys")
    M.set(intc(tasks.KEY_BLOCK), "KeyBlock")
    n_val = tasks.VOCAB_SIZE - tasks.KEY_MAX - 1
    M.set(intc(n_val), "NValues")
    M.set(intc(tasks.KEY_MIN - 1), "NFiller")
    bands = tasks.DEFAULT_BANDS
    M.set(intc(len(bands)), "NBands")
    for b, (lo, hi) in enumerate(bands):
        M.set(intc(lo), "BandLo", b)
        M.set(intc(hi), "BandHi", b)
    M.set(f"1/{n_val}", "Chance")
    src_model = (ROOT / "src" / "model.py").read_text()
    src_gates = (ROOT / "src" / "gates.py").read_text()

    def const(src, name):
        """Value of a module-level numeric constant, read from the source text."""
        return float(re.search(rf"^{name}\s*=\s*([-0-9.]+)", src, re.M).group(1))

    bias = const(src_model, "GATE_BIAS_INIT")
    M.set(f"\\ensuremath{{{bias:.2f}}}", "GateBiasInit")
    a0, hl0 = half_life(bias)
    M.set(f"{a0:.2f}", "InitDecay")
    M.set(intc(hl0), "InitHalfLife")
    M.set(intc(const(src_model, "MLP_HIDDEN")), "MLPHidden")
    M.set(intc(const(src_model, "CONV_KERNEL")), "ConvKernel")
    M.set(f"\\ensuremath{{{const(src_model, 'ABLATED_LOG_DECAY'):.0f}}}", "AblationLogDecay")
    M.set(num(100 * const(src_gates, "ABLATION_FRAC")), "AblationPct")
    M.set(intc(const(src_gates, "ABLATION_MIN_G")), "AblationMinG")
    pc = param_counts()
    for k in ("HoneGone", "HoneGmax", "EthreeGone", "EthreeGfour"):
        M.set(intc(pc[k]), "Params", k)
    # The pre-registration's E3 estimate (prereg.md section 5, "~0.63 M in E3"), for the footnote
    # that sets it against the counted value above.
    est = re.search(r"~([0-9.]+) M in E3", (ROOT / "prereg.md").read_text())
    M.set(est.group(1) if est else None, "ParamsEthreePrereg")

    M.sec("Software: requirements-gpu.lock, results.json meta")
    lock = dict(line.split("==", 1)
                for line in (ROOT / "requirements-gpu.lock").read_text().split() if "==" in line)
    for pkg, nm in (("torch", "TorchVer"), ("triton", "TritonVer"), ("fla-core", "FlaVer")):
        M.set(lock.get(pkg, "").split("+")[0] or None, nm)
    M.set(re.search(r"(\d+\.\d+\.\d+)", meta.get("R", "")).group(1) if meta.get("R") else None,
          "RVer")
    M.set(meta.get("packages", {}).get("lme4"), "LmeVer")

    # ------------------------------------------------------------ statistics settings
    M.sec("Statistics settings: results.json meta (stats.R arguments)")
    delta_pts = 100 * meta["delta"]
    M.set(f(delta_pts, 2), "DeltaPts")
    M.set(f(delta_pts / DELTA_FACTOR, 1), "PilotSDRounded")
    M.set(num(DELTA_FLOOR_PTS), "DeltaFloor")
    M.set(f(DELTA_FACTOR, 2), "DeltaFactor")
    M.set(f(meta["alpha"], 2), "AlphaLevel")
    M.set(intc(meta["bootstrap_reps"]), "BootReps")
    M.set(str(meta["bootstrap_seed"]), "BootSeed")
    M.set(num(100 * meta["success_acc"]), "SuccessPct")
    M.set(num(100 * meta["learned_acc"]), "LearnedPct")
    M.set(intc(len(meta["holm_family"])), "HolmN")

    # ------------------------------------------------------------ runs.csv: pilot, hardware
    M.sec("runs.csv: pilot record, hardware, wall time")
    rows = read_csv(Path(a.runs))
    runs = {}
    for r in rows:
        d = runs.setdefault(r["run_id"], {**r, "accs": []})
        d["accs"].append(fl(r["test_acc"]) if r["test_acc"] != "" else 1 / n_val)
    for d in runs.values():
        d["macro"] = sum(d["accs"]) / len(d["accs"])
    pilot = [d for d in runs.values() if d["exp"].startswith("pilot")]
    M.set(intc(len(pilot)), "RunsPilot")
    p2 = {(int(d["G"]), int(d["seed"])): d["macro"] for d in pilot
          if d["exp"] == "pilot" and int(d["H"]) == 1 and abs(fl(d["lr"]) - 3e-3) < 1e-12}
    gmax = max(g2)
    pseeds = sorted({s for g, s in p2 if g == 1} & {s for g, s in p2 if g == gmax})
    if pseeds:
        diffs = [p2[(gmax, s)] - p2[(1, s)] for s in pseeds]
        M.set(intc(len(pseeds)), "PilotNSeeds")
        M.set(f(100 * statistics.stdev(diffs), 2), "PilotSDRaw")
        g1m = statistics.mean(p2[(1, s)] for s in pseeds)
        M.set(pts(g1m, 0), "PilotGoneMean")
        M.set(spts(statistics.mean(diffs)), "PilotGap")
    else:
        for nm in ("PilotNSeeds", "PilotSDRaw", "PilotGoneMean", "PilotGap"):
            M.set(None, nm)
    M.set(intc(GONOGO_LO_PCT), "GoNoGoLo")
    M.set(intc(GONOGO_HI_PCT), "GoNoGoHi")
    M.set(intc(GONOGO_GAP_PTS), "GoNoGoGap")

    main_exps = {"E1", "E2", "E2ctrl", "E3", "uncued"}
    main = [d for d in runs.values() if d["exp"] in main_exps]
    M.set(intc(len(main)), "NRunsAnalysed")
    M.set(intc(registered - len(main)), "RunsMissing")
    M.set(intc(len([d for d in main if d["exp"] != "uncued"])), "NRunsAnalysedMain")
    M.set(intc(meta.get("n_failed")), "NFailed")
    hw = sorted({(d["cluster"], d["gpu"]) for d in runs.values()})
    M.set(" and ".join(c.capitalize() for c in sorted({c for c, _ in hw})), "Clusters")
    M.set(" and ".join(sorted({g for _, g in hw})), "GPUModel")
    h1_main = [fl(d["wall_s"]) for d in main if int(d["H"]) == 1 and not bad(fl(d["wall_s"]))]
    M.set(intc(statistics.median(h1_main)) if h1_main else None, "MedianWallHone")
    expected = runs_n["Eone"] + runs_n["Etwo"] + runs_n["Etwoctrl"] + runs_n["Ethree"] + \
        runs_n["Uncued"]
    walls = [fl(d["wall_s"]) for d in main]
    complete = len(main) >= expected and not any(bad(w) for w in walls)
    M.set(f(sum(walls) / 3600, 0) if complete else None, "GPUHours")

    # GPU-hours per GPU type (one run per GPU, so wall time = GPU time). H100: the registered
    # grid, i.e. the main grid on Fir plus the DEV-15 tail on Nibi; these are the runs of GPUHours
    # above, which keeps its name for the paper. A100: the DEV-14 rescue grid on Narval. The
    # pilot and the H5 ablation (evaluation only, no wall time in runs.csv) are in neither.
    def gpu_hours(sel, n_expected, gpu):
        """Total hours of the runs in sel; None unless all n_expected ran, on that GPU type."""
        w = [fl(d["wall_s"]) for d in sel]
        ok = len(sel) >= n_expected and not any(bad(x) for x in w) and \
            all(gpu in str(d["gpu"]) for d in sel)
        return sum(w) / 3600 if ok else None

    def is_tail(d):
        """DEV-15 H100 tail: all of E3, and E2-ctrl G = Gmax at the rescue seeds."""
        return d["exp"] == "E3" or (d["exp"] == "E2ctrl" and int(d["G"]) == max(g2)
                                    and int(d["seed"]) in rseeds)

    rescue_runs = [d for d in runs.values() if d["exp"] in RESCUE_EXPS]
    hours = {"H100": gpu_hours(main, expected, "H100"),
             "A100": gpu_hours(rescue_runs, sum(rescue.values()), "A100")}
    M.set(f(hours["H100"], 0), "GPUHoursHhundred")
    M.set(f(hours["A100"], 0), "GPUHoursAhundred")
    tail = [d for d in main if is_tail(d)]
    gpu_report = (
        f"GPU-hours: H100 {f(hours['H100'], 1) or '[TBD]'} ({len(main)} runs: main grid "
        f"{sum(fl(d['wall_s']) for d in main if not is_tail(d)) / 3600:.1f} + tail "
        f"{sum(fl(d['wall_s']) for d in tail) / 3600:.1f}); "
        f"A100 {f(hours['A100'], 1) or '[TBD]'} ({len(rescue_runs)} rescue runs)")

    # ------------------------------------------------------------ theory (proposal constants)
    M.sec("Theory: illustration constants (proposal) and the band table")
    M.set(num(THEORY_RHO), "TheoryRho")
    M.set(num(THEORY_EPS), "TheoryEps")
    M.set(num(THEORY_C), "TheoryC")
    lo_f = math.log(2) / math.log(1 / THEORY_RHO)
    hi_f = THEORY_C * math.log(2) / math.log(1 / THEORY_EPS)
    M.set(f(lo_f, 2), "WinLoFactor")
    M.set(f(hi_f, 2), "WinHiFactor")

    def win(b):
        """The theory's (lower, upper) half-life window for band b."""
        lo, hi = bands[b]
        return lo_f * hi, hi_f * lo

    widths = [math.log2(win(b)[1] / win(b)[0]) for b in range(len(bands))]
    M.set(f(statistics.mean(widths), 2), "WinWidthOct")
    steps_oct = [math.log2(bands[b + 1][0] / bands[b][0]) for b in range(len(bands) - 1)]
    M.set(f(statistics.mean(steps_oct), 2), "BandStepOct")
    ratios = [win(b + 1)[0] / win(b)[1] for b in range(len(bands) - 1)]
    M.set(f(100 * (max(ratios) - 1), 1), "AdjGapMaxPct")
    touch = [b for b, r in enumerate(ratios) if r <= 1]
    M.set(", ".join(f"b{b} and b{b + 1}" for b in touch) if touch else "none", "AdjTouchPairs")
    M.set(f(100 * (1 - min(ratios)), 1) if touch else "0", "AdjOverlapPct")
    used = {1: [3], 2: [0, 7], 4: [0, 2, 5, 7], 8: list(range(8))}
    sep = [math.log2(bands[u[i + 1]][0] / bands[u[i]][0])
           for m in (2, 4) for i, u in [(i, used[m]) for i in range(len(used[m]) - 1)]]
    M.set(f(min(sep), 1), "UsedBandSepMinOct")
    gm = [math.sqrt(lo * hi) for lo, hi in bands]
    M.set(intc(gm[7] / gm[0]), "MtwoLagRatio")
    M.set(f(math.log2(gm[7] / gm[0]), 1), "MtwoGapOct")

    # ------------------------------------------------------------ descriptives
    M.sec("Descriptives: tables/descriptives_cells.csv")
    cells = read_csv(stats / "tables" / "descriptives_cells.csv")

    def cell(exp, G, m=None, bands_=None):
        """The descriptives row of one cell, or None."""
        for c in cells:
            if c["exp"] == exp and int(c["G"]) == G and (m is None or int(c["m"]) == m) and \
                    (bands_ is None or c["bands"] == bands_):
                return c
        return None

    for G in grid_axis(e1, "model.G"):
        for b in (0, 7):
            c = cell("E1", G, bands_=str(b))
            M.set(pts(fl(c["mean"])) if c else None, "E1", f"b{b}", f"G{G}", "Acc")
            M.set(pts(fl(c["sd"])) if c else None, "E1", f"b{b}", f"G{G}", "SD")
            M.set(pts(fl(c["success_rate"]), 0) if c else None, "E1", f"b{b}", f"G{G}", "Succ")
    b0min = min(fl(cell("E1", G, bands_="0")["mean"]) for G in grid_axis(e1, "model.G"))
    M.set(f(math.floor(b0min * 1e4) / 100, 2), "E1", "b0", "MinAcc")
    for m in (1, 2, 4, 8):
        for G in g2:
            c = cell("E2", G, m=m)
            M.set(pts(fl(c["mean"])) if c else None, "E2", f"m{m}", f"G{G}", "Acc")
            M.set(pts(fl(c["sd"])) if c else None, "E2", f"m{m}", f"G{G}", "SD")
            M.set(pts(fl(c["success_rate"]), 0) if c else None, "E2", f"m{m}", f"G{G}", "Succ")
    m2_succ = [fl(cell("E2", G, m=2)["success_rate"]) for G in g2]
    M.set(intc(sum(1 for s in m2_succ if s == 0)), "E2", "m2", "NZeroSucc")
    for G in grid_axis(e2c, "model.G"):
        c = None if "H2b" in tbd else cell("E2ctrl", G)
        M.set(pts(fl(c["mean"])) if c else None, "E2ctrl", f"G{G}", "Acc")
        M.set(pts(fl(c["success_rate"]), 0) if c else None, "E2ctrl", f"G{G}", "Succ")
    for G in grid_axis(unc, "model.G"):
        c = cell("uncued", G)
        M.set(pts(fl(c["mean"])) if c else None, "Uncued", f"G{G}", "Acc")
        M.set(pts(fl(c["sd"])) if c else None, "Uncued", f"G{G}", "SD")
        M.set(pts(fl(c["success_rate"]), 0) if c else None, "Uncued", f"G{G}", "Succ")

    # ------------------------------------------------------------ verdicts and tests
    M.sec("Verdicts: results.json")
    verdict_text = {"confirmed": "confirmed", "not confirmed": "not confirmed",
                    "partial": "partial", "rejected": "rejected",
                    "not evaluable": "not evaluable"}
    for h in ("H1", "H2a", "H2b", "H3", "H5"):
        v = res["verdicts"].get(h, {}).get("verdict")
        M.set(None if h in tbd or v is None else verdict_text.get(v, v), h, "Verdict")

    FIELDS_PAIRED = ("est", "ci", "boot", "p", "holm", "n", "pass")

    def test_macros(tid, parts, fields=FIELDS_PAIRED, scale_pts=True, nd=1, force_tbd=False):
        """Macros <parts><Field> for one test; every field is [TBD] if the test is absent."""
        tt = None if force_tbd else tests.get(tid)
        ok = tt is not None and tt.get("method") != "not run"
        g = (lambda k: tt.get(k)) if ok else (lambda k: None)
        conv = spts if scale_pts else (lambda x, nd=nd: sgn(x, nd))
        if "est" in fields:
            M.set(conv(g("estimate"), nd), *parts, "Est")
        if "ci" in fields:
            M.set(conv(g("ci_lo"), nd), *parts, "CILo")
            M.set(conv(g("ci_hi"), nd), *parts, "CIHi")
        if "boot" in fields:
            M.set(conv(g("ci_boot_lo"), nd), *parts, "BootLo")
            M.set(conv(g("ci_boot_hi"), nd), *parts, "BootHi")
        if "tost" in fields:
            M.set(conv(g("ci_tost_lo"), nd), *parts, "TostLo")
            M.set(conv(g("ci_tost_hi"), nd), *parts, "TostHi")
        if "p" in fields:
            M.set(pval(g("p")), *parts, "P")
        if "holm" in fields:
            M.set(pval(g("p_holm")), *parts, "PHolm")
        if "n" in fields:
            M.set(intc(g("n")), *parts, "N")
        if "pass" in fields:
            ps = g("pass")
            M.set(None if ps is None else ("passes" if ps else "does not pass"), *parts, "Pass")

    M.sec("H1 (Holm): tables/tests.csv")
    for b in ("b0", "b7", "b3"):
        test_macros(f"H1_{b}", ("H1", b), force_tbd="H1" in tbd)
    M.set(f(100 * tests["H1_b0"]["ci_hi"], 4) if "H1" not in tbd else None, "H1", "b0", "CIHiFine")

    M.sec("H2a (Holm), G*, secondary LMM")
    test_macros("H2a", ("H2a",), ("est", "ci", "p", "holm", "n", "pass"), scale_pts=False, nd=3,
                force_tbd="H2a" in tbd)
    test_macros("H2a_lmm_logit_acc", ("H2a", "Lmm"), ("est", "ci", "p"), scale_pts=False, nd=3,
                force_tbd="H2a" in tbd)
    gpat = res["verdicts"].get("H2a", {}).get("gstar_pattern")
    M.set(None if gpat is None else ("passes" if gpat else "does not pass"), "H2a", "GstarPattern")
    for row in res["G_star"]["table"]:
        m = row["m"]
        M.set(intc(row["G_star"]), "Gstar", f"m{m}")
        M.set(intc(row["boot_median"]), "Gstar", f"m{m}", "BootMed")
        M.set(intc(row["ci_lo"]), "Gstar", f"m{m}", "Lo")
        M.set(intc(row["ci_hi"]), "Gstar", f"m{m}", "Hi")
        M.set(pts(row.get(f"p_boot_G{gmax}"), 0), "Gstar", f"m{m}", "PBootGmax")
        M.set(pts(row.get("p_boot_G1"), 0), "Gstar", f"m{m}", "PBootGone")
    for m in (4, 8):
        tt = tests.get(f"Gstar_m{m}_G1", {})
        M.set(spts(tt.get("estimate")), "Gstar", f"m{m}", "GoneEst")
        M.set(spts(tt.get("ci_lo")), "Gstar", f"m{m}", "GoneCILo")
        M.set(spts(tt.get("ci_hi")), "Gstar", f"m{m}", "GoneCIHi")

    M.sec("H2b and H3 (Holm; forced to TBD while listed in --tbd)")
    test_macros("H2b", ("H2b",), FIELDS_PAIRED + ("tost",), force_tbd="H2b" in tbd)
    test_macros("H3", ("H3",), ("p", "holm", "n", "pass"), force_tbd="H3" in tbd)
    test_macros("H3_LRT", ("H3", "LRT"), ("p", "n"), force_tbd="H3" in tbd)

    M.sec("H5 (Holm): tables/tests.csv, tables/h5_drops.csv")
    for cmp_ in ("random", "short"):
        test_macros(f"H5_long_vs_{cmp_}", ("H5", "LongVs", cmp_),
                    ("est", "boot", "p", "holm", "n", "pass"), force_tbd="H5" in tbd)
    drops = read_csv(stats / "tables" / "h5_drops.csv")
    for k in ("long", "random", "short"):
        v = [fl(r[f"drop_{k}"]) for r in drops]
        M.set(pts(statistics.mean(v)) if v and "H5" not in tbd else None, "H5", "Drop", k)

    M.sec("H4 (exploratory): h4_gmm.json")
    h4p = stats / "h4_gmm.json"
    h4 = json.loads(h4p.read_text()) if h4p.exists() else {}
    for m in (1, 2, 4, 8):
        pm = h4.get("per_m", {}).get(str(m))
        if pm:
            ks = list(pm["per_run_k"].values())
            M.set(intc(pm["pooled_k"]), "H4", "PooledK", f"m{m}")
            M.set(intc(sum(abs(k - m) <= 1 for k in ks)), "H4", "NWithin", f"m{m}")
            M.set(intc(len(ks)), "H4", "NRuns", f"m{m}")
            M.set(f"{min(ks)}--{max(ks)}", "H4", "KRange", f"m{m}")
        else:
            for nm in ("H4", "PooledK", "H4", "NWithin", "H4", "NRuns", "H4", "KRange"):
                M.set(None, nm, f"m{m}")

    M.sec("Time-to-learn (exploratory): tables/tests.csv TTL_cox_*, time_to_learn_median.csv")
    for tid, pre in (("TTL_cox_all", "All"), ("TTL_cox_m1", "m1"), ("TTL_cox_m2", "m2"),
                     ("TTL_cox_m4", "m4"), ("TTL_cox_m8", "m8"), ("TTL_cox_b7", "b7")):
        tt = tests.get(tid, {})
        M.set(f(tt.get("estimate"), 2), "Ttl", pre, "HR")
        M.set(f(tt.get("ci_lo"), 2), "Ttl", pre, "Lo")
        M.set(f(tt.get("ci_hi"), 2), "Ttl", pre, "Hi")
        M.set(pval(tt.get("p")), "Ttl", pre, "P")
        M.set(intc(tt.get("n")), "Ttl", pre, "N")
        ev_ = re.search(r"events (\d+)", tt.get("note", "") or "")
        M.set(intc(int(ev_.group(1))) if ev_ else None, "Ttl", pre, "Events")
    ttl = read_csv(stats / "tables" / "time_to_learn_median.csv")

    def ttl_row(G, m, band):
        """The time-to-learn row of one (G, m, band), or None."""
        for r in ttl:
            if int(r["G"]) == G and int(r["m"]) == m and r["band_id"] == band:
                return r
        return None

    for G in (1, gmax):
        for m, band in ((1, "all"), (4, "7")):
            r = ttl_row(G, m, band)
            med = r["median"] if r and r["median"] not in ("", "NA") else None
            M.set(intc(fl(med)) if med else None, "TtlMed", f"m{m}", f"b{band}", f"G{G}")
            M.set(f"{r['events']}/{r['n']}" if r else None, "TtlEvents", f"m{m}", f"b{band}",
                  f"G{G}")

    # ------------------------------------------------------------ diagnostics (exploratory)
    M.sec("Exploratory diagnostics (post hoc): results/final/exploratory/*.csv")
    diag = None if a.diagnostics == "none" else Path(a.diagnostics)

    def dcsv(name):
        """Rows of one diagnostics table, or None if the folder or file is absent."""
        p = diag / name if diag else None
        return read_csv(p) if p and p.exists() else None

    e1b7 = dcsv("1_e1_b7_runs.csv")
    if e1b7:
        for G in grid_axis(e1, "model.G"):
            rr = [r for r in e1b7 if int(r["G"]) == G]
            M.set(intc(sum(fl(r["test_b7"]) >= LEARNED for r in rr)), "Diag", "b7", f"G{G}",
                  "NLearned")
            M.set(intc(len(rr)), "Diag", "b7", f"G{G}", "N")
        g1 = [r for r in e1b7 if int(r["G"]) == 1]
        M.set(intc(sum(fl(r["L0_frac_hl_ge_724"]) == 1 and fl(r["L1_frac_hl_ge_724"]) == 1
                       for r in g1)), "Diag", "G1", "AllLong")
        hl = [fl(r[k]) for r in g1 for k in ("L0_median_hl", "L1_median_hl")]
        M.set(f"\\ensuremath{{10^{{{int(math.floor(math.log10(min(hl))))}}}}}", "Diag", "G1",
              "MinHLPow")
        for G in (8, gmax):
            rr = [r for r in e1b7 if int(r["G"]) == G]
            for lab, sel in (("Learned", lambda r: fl(r["test_b7"]) >= LEARNED),
                             ("NotLearned", lambda r: fl(r["test_b7"]) < LEARNED)):
                fr = [fl(r["L1_frac_hl_ge_724"]) for r in rr if sel(r)]
                M.set(f"{min(fr):.2f}" if fr else None, "Diag", "LoneFrac", f"G{G}", lab, "Min")
                M.set(f"{max(fr):.2f}" if fr else None, "Diag", "LoneFrac", f"G{G}", lab, "Max")
                acc = [fl(r["test_b7"]) for r in rr if sel(r)]
                M.set(pts(min(acc), 0) if acc else None, "Diag", "Acc", f"G{G}", lab, "Min")
                M.set(pts(max(acc), 0) if acc else None, "Diag", "Acc", f"G{G}", lab, "Max")
        M.set(intc(gmax), "DiagGroupsPerLayer")
    m4 = dcsv("2_m4_band_order.csv")
    if m4:
        def st(r, b):
            """Step at which band b left chance in run r, or None if it never did."""
            v = r[f"leave_chance_b{b}"]
            return fl(v) if v != "" else None

        both = [r for r in m4 if st(r, 5) is not None and st(r, 7) is not None]
        M.set(intc(len(m4)), "Diag", "m4", "N")
        M.set(intc(len(both)), "Diag", "m4", "Both")
        M.set(intc(sum(st(r, 5) < st(r, 7) for r in both)), "Diag", "m4", "BfiveFirst")
        M.set(intc(sum(st(r, 5) == st(r, 7) for r in both)), "Diag", "m4", "Tie")
        gaps = [st(r, 7) - st(r, 5) for r in both]
        M.set(intc(statistics.median(gaps)) if gaps else None, "Diag", "m4", "MedGap")
        M.set(intc(sum(fl(r["test_b7"]) >= LEARNED and fl(r["test_b5"]) < LEARNED for r in m4)),
              "Diag", "m4", "SevenWithoutFive")
        M.set(intc(sum(fl(r["test_b5"]) >= LEARNED and fl(r["test_b7"]) < LEARNED for r in m4)),
              "Diag", "m4", "FiveWithoutSeven")
        M.set(intc(sum(fl(r["test_b7"]) >= LEARNED for r in m4)), "Diag", "m4", "SevenLearned")
    m2 = dcsv("2_m2_b7_per_run.csv")
    if m2:
        M.set(intc(len(m2)), "Diag", "m2", "N")
        M.set(intc(sum(fl(r["test_b0"]) >= LEARNED for r in m2)), "Diag", "m2", "BzeroLearned")
        M.set(intc(sum(r["b7_steps_to_leave_chance"] != "" for r in m2)), "Diag", "m2",
              "BsevenLeave")
        M.set(intc(sum(fl(r["test_b7"]) >= LEARNED for r in m2)), "Diag", "m2", "BsevenLearned")

    if diag is None or not (e1b7 and m4 and m2):
        names = [n for _, n in M.order if n.startswith("Diag")]
        print(f"diagnostics missing: {len(names)} Diag macros written", file=sys.stderr)

    # ------------------------------------------------------------ run totals and capacity
    M.sec("Run totals and E3 capacity: configs, src/model.py")
    M.set(intc(registered + sum(rescue.values())), "RunsStudy")
    holm_pass = [bool(tests.get(t, {}).get("pass")) for t in meta["holm_family"]]
    M.set(None if tbd else intc(sum(holm_pass)), "HolmNPass")
    M.set(None if tbd else intc(len(holm_pass) - sum(holm_pass)), "HolmNFail")
    kw_h1 = m_["n_heads"] * m_["head_dim"]
    kw_e3 = e3["model"]["n_heads"] * e3["model"]["head_dim"]
    M.set(intc(kw_h1), "KeyWidthHone")
    M.set(intc(kw_e3), "KeyWidthEthree")
    M.set(num(kw_e3 / kw_h1), "KeyWidthRatio")
    M.set(f(100 * (pc["EthreeGone"] / pc["HoneGone"] - 1), 0), "ParamsEthreeMorePct")

    # ------------------------------------------------------------ descriptives, continued
    M.sec("Descriptives, continued (tables/descriptives_cells.csv): success counts, E1 b7 range, "
          "E2-ctrl SD, E3 cells")

    def succ_n(c):
        """Number of successful runs in a cell (success rate x n), or None."""
        return None if c is None else intc(round(fl(c["success_rate"]) * fl(c["n"])))

    for G in grid_axis(e1, "model.G"):
        for b in (0, 7):
            M.set(succ_n(cell("E1", G, bands_=str(b))), "E1", f"b{b}", f"G{G}", "SuccN")
        c = cell("E1", G, bands_="7")
        M.set(pts(fl(c["min"]), 0) if c else None, "E1", "b7", f"G{G}", "Min")
        M.set(pts(fl(c["max"]), 0) if c else None, "E1", "b7", f"G{G}", "Max")
    for m in (1, 2, 4, 8):
        ns = []
        for G in g2:
            c = cell("E2", G, m=m)
            M.set(succ_n(c), "E2", f"m{m}", f"G{G}", "SuccN")
            ns.append(round(fl(c["success_rate"]) * fl(c["n"])) if c else None)
        ok = all(n is not None for n in ns)
        M.set(intc(min(ns)) if ok else None, "E2", f"m{m}", "SuccNMin")
        M.set(intc(max(ns)) if ok else None, "E2", f"m{m}", "SuccNMax")
        M.set(intc(sum(ns)) if ok else None, "E2", f"m{m}", "SuccNTotal")
    M.set(intc(len(g2) * len(seeds)), "RunsPerM")
    for G in grid_axis(e2c, "model.G"):
        c = None if "H2b" in tbd else cell("E2ctrl", G)
        M.set(pts(fl(c["sd"])) if c else None, "E2ctrl", f"G{G}", "SD")
        M.set(succ_n(c), "E2ctrl", f"G{G}", "SuccN")
    for G in grid_axis(unc, "model.G"):
        M.set(succ_n(cell("uncued", G)), "Uncued", f"G{G}", "SuccN")
    for m in (4, 8):
        for G in g3:
            c = None if "H3" in tbd else cell("E3", G, m=m)
            M.set(pts(fl(c["mean"])) if c else None, "E3", f"m{m}", f"G{G}", "Acc")
            M.set(pts(fl(c["sd"])) if c else None, "E3", f"m{m}", f"G{G}", "SD")
            M.set(succ_n(c), "E3", f"m{m}", f"G{G}", "SuccN")

    # ------------------------------------------------------------ H3 detail and the replication
    M.sec("H3 comparisons at each matched H*G, and the A100 replication (outside Holm): "
          "results.json")
    h3_tbd, h2b_tbd = "H3" in tbd, "H2b" in tbd
    for hg in (4, 8, 16):
        test_macros(f"H3_TOST_HG{hg}", ("H3", f"HG{hg}"), ("est", "ci", "boot", "p"),
                    force_tbd=h3_tbd)
        test_macros(f"H3_rep_a100_TOST_HG{hg}", ("H3", "Rep", f"HG{hg}"), ("est", "ci", "p"),
                    force_tbd=h3_tbd)

    def lrt_macros(tid, parts, force_tbd):
        """Estimate (logit scale) and scientific-notation p of an H3 likelihood-ratio test."""
        tt = None if force_tbd else tests.get(tid)
        M.set(f(tt.get("estimate"), 2) if tt else None, *parts, "Est")
        M.set(psci(tt.get("p")) if tt else None, *parts, "PSci")

    lrt_macros("H3_LRT", ("H3", "LRT"), h3_tbd)
    lrt_macros("H3_rep_a100_LRT", ("H3", "Rep", "LRT"), h3_tbd)
    test_macros("H3_rep_a100_LRT", ("H3", "Rep", "LRT"), ("n",), force_tbd=h3_tbd)
    test_macros("H3_rep_a100", ("H3", "Rep"), ("p", "n"), force_tbd=h3_tbd)
    test_macros("H2b_rep_a100", ("H2b", "Rep"), ("est", "ci", "boot", "tost", "p", "n", "pass"),
                force_tbd=h2b_tbd)
    test_macros("XHW_E2", ("Xhw", "E2"), ("est", "ci", "p", "n"), force_tbd=h3_tbd)

    def abs_pts(tid, hyp):
        """Size of a test's estimate in points, unsigned, for "better by x points" sentences."""
        tt = None if hyp in tbd else tests.get(tid)
        return None if not tt or bad(tt.get("estimate")) else f(abs(100 * tt["estimate"]))

    M.set(abs_pts("H1_b7", "H1"), "H1", "b7", "EstAbs")
    for hg in (4, 8, 16):
        M.set(abs_pts(f"H3_TOST_HG{hg}", "H3"), "H3", f"HG{hg}", "EstAbs")
    for cmp_ in ("random", "short"):
        M.set(abs_pts(f"H5_long_vs_{cmp_}", "H5"), "H5", "LongVs", cmp_, "EstAbs")

    # ------------------------------------------------------------ power of the equivalence tests
    M.sec("Power of the equivalence tests: SD of the seed-paired differences (runs.csv), TOST "
          "interval (results.json)")

    def paired_diffs(exp, m, g_a, g_b):
        """Seed-paired macro-accuracy differences acc(g_a) - acc(g_b), as proportions: one per
        seed that has both runs."""
        acc = {(int(d["G"]), int(d["seed"])): d["macro"] for d in runs.values()
               if d["exp"] == exp and int(d["m"]) == m and int(d["H"]) == 1}
        ss = sorted({s for g, s in acc if g == g_a} & {s for g, s in acc if g == g_b})
        return [acc[(g_a, s)] - acc[(g_b, s)] for s in ss]

    def paired_sd(exp, m, g_a, g_b):
        """SD, in points, of the seed-paired macro-accuracy differences acc(g_a) - acc(g_b)."""
        d = paired_diffs(exp, m, g_a, g_b)
        return 100 * statistics.stdev(d) if len(d) >= 2 else None

    sd_h2b = None if h2b_tbd else paired_sd("E2ctrl", 4, 1, gmax)
    sd_e2 = paired_sd("E2", 4, 1, gmax)
    M.set(f(sd_h2b), "H2b", "PairSD")
    M.set(f(sd_e2), "E2", "m4", "PairSD")
    pilot_sd = 100 * statistics.stdev(diffs) if pseeds else None
    M.set(f(sd_h2b / pilot_sd, 0) if sd_h2b and pilot_sd else None, "H2b", "SDRatio")
    M.set(f(sd_e2 / pilot_sd, 0) if sd_e2 and pilot_sd else None, "E2", "m4", "SDRatio")
    tt = None if h2b_tbd else tests.get("H2b")
    half = 100 * (tt["ci_tost_hi"] - tt["ci_tost_lo"]) / 2 if tt else None
    M.set(f(half), "H2b", "TostHalfWidth")
    # TOST can pass only if the 90 % half-width t * SD / sqrt(n) is below delta; with the same n
    # and t that is SD < delta * SD_observed / half-width_observed.
    M.set(f(delta_pts * sd_h2b / half) if sd_h2b and half else None, "TostMaxSD")

    # ------------------------------------------------------------ uncued row, descriptive
    M.sec("Uncued row, descriptive (runs.csv): seed-paired difference G = Gmax minus G = 1 with "
          "its 95 % t interval; not a registered test")
    uncued_m = len(unc["task"]["band_ids"])
    for value, field in zip(t_interval(paired_diffs("uncued", uncued_m, gmax, 1)),
                            ("Est", "CILo", "CIHi")):
        M.set(spts(value), "Uncued", f"G{gmax}", "Minus", "G1", field)

    # ------------------------------------------------------------ seed pairing (needs torch)
    M.sec("Seed pairing: parameter tensors identical at initialization for G = 1 and G = Gmax, "
          "same seed (src/model.py)")
    n_tensors, n_same = init_tensor_overlap(n_heads=m_["n_heads"], d_k=m_["head_dim"],
                                            d_v=m_["head_dim"])
    M.set(intc(n_tensors), "InitTensors")
    M.set(intc(n_same), "InitTensorsShared")
    M.set(intc(n_tensors - n_same), "InitTensorsDiffer")

    # ------------------------------------------------------------ H5: how uneven the drops are
    M.sec("H5, descriptive: tables/h5_drops.csv and the ablation table")
    if "H5" in tbd:
        for nm in ("NBaselineLearned", "NBaselineNotLearned", "NAllCollapse", "KernelsMaxDiff"):
            M.set(None, "H5", nm)
    else:
        abl = read_csv(ROOT / meta["ablation_csv"])
        long_band = {r["run_id"]: r["long_band"] for r in drops}
        base = {r["run_id"]: fl(r["acc_baseline"]) for r in abl
                if r["band_id"] == long_band.get(r["run_id"])}
        n_learned = sum(base[r["run_id"]] >= LEARNED for r in drops)
        M.set(intc(n_learned), "H5", "NBaselineLearned")
        M.set(intc(len(drops) - n_learned), "H5", "NBaselineNotLearned")
        M.set(intc(sum(min(fl(r[f"drop_{k}"]) for k in ("long", "random", "short")) > LEARNED
                       for r in drops)), "H5", "NAllCollapse")
        # The ablation's baseline is scored on the recurrent kernel, the run's recorded test accuracy
        # on the chunked kernel: the largest difference over run x band, in points.
        chunk = {(r["run_id"], r["band_id"]): fl(r["test_acc"]) for r in rows}
        rec = {(r["run_id"], r["band_id"]): fl(r["acc_baseline"]) for r in abl}
        gaps = [abs(rec[k] - chunk[k]) for k in rec if k in chunk and not bad(chunk[k])]
        M.set(pts(max(gaps), 2) if gaps and len(gaps) == len(rec) else None,
              "H5", "Kernels", "MaxDiff")

    # ------------------------------------------------------------ diagnostics, continued
    M.sec("Exploratory diagnostics, continued (post hoc): results/final/exploratory/*.csv")
    if m4:
        for G in (1, gmax):
            M.set(intc(sum(fl(r["test_b7"]) >= LEARNED for r in m4 if int(r["G"]) == G)),
                  "Diag", "m4", "b7", "Learned", f"G{G}")
    f9 = dcsv("f9_m4_b5_b7_steps.csv")
    if f9:
        def s50(r, b):
            """First eval step at which band b passed 50 % validation accuracy, or None."""
            v = r[f"step_b{b}_gt50"]
            return fl(v) if v != "" else None

        both = [r for r in f9 if s50(r, 5) is not None and s50(r, 7) is not None]
        late5 = [r for r in both if s50(r, 5) >= s50(r, 7)]
        M.set(intc(len(both)), "Diag", "m4", "Fifty", "Both")
        M.set(intc(len(both) - len(late5)), "Diag", "m4", "Fifty", "BfiveFirst")
        M.set(intc(len(late5)), "Diag", "m4", "Fifty", "BsevenFirst")
        one = late5[0] if len(late5) == 1 else None
        M.set(intc(int(one["G"])) if one else None, "Diag", "m4", "Fifty", "ExcG")
        M.set(intc(int(one["seed"])) if one else None, "Diag", "m4", "Fifty", "ExcSeed")
        M.set(intc(s50(one, 5) - s50(one, 7)) if one else None, "Diag", "m4", "Fifty", "ExcGap")
        M.set(intc(sum(s50(r, 7) is not None and s50(r, 5) is None for r in f9)),
              "Diag", "m4", "Fifty", "SevenOnly")

    M.sec("Kernel-range check (post hoc): exploratory/kernel_range_check.csv, "
          "analysis/exploratory/kernel_range_check.py")
    # Made by kernel_range_check.py from the final checkpoints, not by diagnostics.py, so a
    # fresh diagnostics folder does not hold it: fall back to the committed copy.
    kr = dcsv("kernel_range_check.csv") or read_csv(FINAL / "exploratory" /
                                                    "kernel_range_check.csv")
    src_kr = (ROOT / "analysis" / "exploratory" / "kernel_range_check.py").read_text()
    kr_thr, kr_tol = const(src_kr, "THRESHOLD"), const(src_kr, "TOLERANCE")
    kr_runs = {}
    for r in kr:
        kr_runs.setdefault(r["run_id"], []).append(abs(fl(r["diff"])))
    M.set(intc(len(kr_runs)), "KernelCheck", "Runs")
    M.set(intc(sum(max(v) <= kr_tol for v in kr_runs.values())), "KernelCheck", "Pass")
    M.set(intc(len(kr)), "KernelCheck", "Values")
    M.set(f(100 * max(max(v) for v in kr_runs.values()), 2), "KernelCheck", "MaxDiff")
    M.set(num(100 * kr_tol), "KernelCheck", "Tol")
    M.set(f"\\ensuremath{{{kr_thr:.0f}}}", "KernelCheck", "Threshold")
    M.set(f"\\ensuremath{{{min(fl(r['min_group_mean_log_decay']) for r in kr):.1f}}}",
          "KernelCheck", "MinLogDecay")
    M.set(intc(min(int(r["G"]) for r in kr)), "KernelCheck", "MinG")

    M.sec("Figure directories as the paper sees them (--figdir; copy the figures there)")
    M.set(a.figdir if (stats / "figures").exists() else None, "FigDir")
    M.set(a.figdir if diag and diag.exists() else None, "DiagDir")

    def rel(x):
        """x relative to the repo root ("none" stays as it is)."""
        return x if x == "none" else os.path.relpath(os.path.abspath(x), ROOT)

    src = (f"% stats: {rel(a.stats)}; runs: {rel(a.runs)}; diagnostics: {rel(a.diagnostics)}; "
           f"forced TBD: {', '.join(sorted(tbd)) or 'none'}")
    M.write(Path(a.out), "% Generated by analysis/paper_numbers.py. Do not edit by hand.\n" + src)
    print(f"{len(M.items)} macros -> {rel(a.out)} (forced TBD: {sorted(tbd) or 'none'})")
    print(gpu_report)


if __name__ == "__main__":
    main()
