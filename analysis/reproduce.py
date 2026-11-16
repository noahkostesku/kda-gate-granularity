"""Rebuild every reported table, figure, exploratory output and numbers.tex with one command.

    python analysis/reproduce.py                        # writes to analysis/out/ (not in git)
    python analysis/reproduce.py --out results/final    # regenerate the committed outputs in place

It runs on a laptop in a few minutes and needs no GPU. Run it from anywhere: every path below is
relative to the repo root, and only relative paths are passed on, so no machine-specific path ends
up in an output or a log. The README ("Reproduce the analysis") says how to check a reproduction
against the committed outputs, and what this script does not rebuild.

Inputs
  results/final/runs.csv       one row per run x band, all 479 runs (made by scripts/collect.py)
  results/final/ablation.csv   the H5 ablation (made by scripts/run_ablation.py)
  results/gates/<cluster>/     gate summaries, one .npz per run (the H4 figure)
  results/dev15_cutoff.json    the DEV-15 cutoff record: which runs H2b and H3 use
  results/runs/<cluster>/      the per-run JSONs. Not in git: unpack the data package first
                               (README, "Raw run data"). Only step 3 needs them.

Steps, and what each writes under <out>
  1. analysis/stats.R --dev15 results/dev15_cutoff.json    every test and verdict
       analysis/results.json, analysis/tables/*.csv, stats.log
  2. analysis/figures.py                                   the planned figures
       analysis/figures/*.png and *.pdf, analysis/h4_gmm.json, figures.log
  3. analysis/exploratory/diagnostics.py                   post hoc exploratory diagnostics
       exploratory/*.csv, *.png, *.pdf
       Skipped with a message when results/runs/ is absent; step 4 then reads the committed
       copies in results/final/exploratory/.
  4. analysis/paper_numbers.py                             every number the paper prints
       numbers.tex, paper_numbers.log

Each .log file is the standard output of its step. Warnings (standard error) go to the terminal
only, so the logs do not depend on the machine.

Needs Rscript (R >= 4 with lme4, survival, boot, jsonlite) and requirements-analysis.txt.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_CSV = "results/final/runs.csv"
ABLATION_CSV = "results/final/ablation.csv"
GATES = "results/gates"
RAW_RUNS = "results/runs"
DEV15 = "results/dev15_cutoff.json"
COMMITTED_DIAGNOSTICS = "results/final/exploratory"
# the tables analysis/paper_numbers.py reads from the diagnostics folder
DIAGNOSTIC_TABLES = ("1_e1_b7_runs.csv", "2_m4_band_order.csv", "2_m2_b7_per_run.csv",
                     "f9_m4_b5_b7_steps.csv")


def repo_relative(path: str) -> str:
    """A path from the command line, rewritten relative to the repo root (a relative path is read
    from there). A path outside the repo stays absolute, and then shows up in the logs."""
    full = Path(path) if os.path.isabs(path) else ROOT / path
    full = Path(os.path.abspath(full))
    return os.path.relpath(full, ROOT) if full.is_relative_to(ROOT) else str(full)


def run_step(title: str, program: str, args: list[str], log: Path | None = None):
    """Run one step ("Rscript" or "python") from the repo root, echo its standard output and save
    it to `log`. The echoed command names the program without the interpreter's full path."""
    print(f"\n== {title}\n+ {program} {shlex.join(args)}", flush=True)
    exe = {"Rscript": shutil.which("Rscript"), "python": sys.executable}[program]
    proc = subprocess.run([exe, *args], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    sys.stdout.write(proc.stdout)
    sys.stdout.flush()
    if log is not None:
        log.write_text(proc.stdout)
    if proc.returncode != 0:
        sys.exit(f"{title}: failed with exit code {proc.returncode}")


def make_runs_csv_path_relative(results_json: Path, runs_csv: str):
    """Replace the absolute runs.csv path that stats.R records in results.json ("meta":
    "runs_csv") with the relative one. stats.R is frozen (prereg.md section 10), so the path is
    corrected here. Only that one string changes; the file is not re-serialized."""
    text = results_json.read_text()
    new, n = re.subn(r'("runs_csv": )"[^"\n]*"', lambda m: m.group(1) + json.dumps(runs_csv), text,
                     count=1)
    if n != 1:
        sys.exit(f'{results_json}: no "runs_csv" entry found')
    results_json.write_text(new)


def main():
    """Parse the command line and run the four steps in order."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="analysis/out",
                   help="output folder, relative to the repo root (default: analysis/out; "
                        "results/final regenerates the committed outputs in place)")
    p.add_argument("--boot", default="10000",
                   help="bootstrap resamples in stats.R (default 10000, the registered value)")
    a = p.parse_args()

    if shutil.which("Rscript") is None:
        sys.exit("Rscript not found: install R >= 4 with the packages lme4, survival, boot and "
                 "jsonlite")

    out = repo_relative(a.out)                                  # what the steps and logs see
    out_dir = Path(out) if os.path.isabs(out) else ROOT / out   # the same folder, for this script
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = f"{out}/analysis"

    # 1. statistics: every test, verdict and table
    run_step("1/4 statistics (analysis/stats.R)", "Rscript",
             ["analysis/stats.R", "--runs", RUNS_CSV, "--ablation", ABLATION_CSV,
              "--out", stats_dir, "--boot", a.boot, "--dev15", DEV15],
             out_dir / "stats.log")
    make_runs_csv_path_relative(out_dir / "analysis" / "results.json", RUNS_CSV)

    # 2. figures, drawn from the same inputs and from results.json
    run_step("2/4 figures (analysis/figures.py)", "python",
             ["analysis/figures.py", "--runs", RUNS_CSV, "--ablation", ABLATION_CSV,
              "--gates", GATES, "--stats", stats_dir],
             out_dir / "figures.log")

    # 3. exploratory diagnostics, which read the per-run JSONs of the data package
    diagnostics = f"{out}/exploratory"
    if any((ROOT / RAW_RUNS).glob("*/*.json")):
        run_step("3/4 exploratory diagnostics (analysis/exploratory/diagnostics.py)", "python",
                 ["analysis/exploratory/diagnostics.py", "--out", diagnostics])
    else:
        print(f"\n== 3/4 exploratory diagnostics: SKIPPED, {RAW_RUNS}/<cluster>/*.json not found.\n"
              f"   Unpack the data package at the repo root to rebuild them (README, \"Raw run "
              f"data\").")
    if not all((out_dir / "exploratory" / t).exists() for t in DIAGNOSTIC_TABLES):
        diagnostics = COMMITTED_DIAGNOSTICS
        print(f"   numbers.tex will read the committed diagnostics in {diagnostics}/")

    # 4. numbers.tex: the final run forces no hypothesis to [TBD]
    run_step("4/4 paper numbers (analysis/paper_numbers.py)", "python",
             ["analysis/paper_numbers.py", "--stats", stats_dir, "--runs", RUNS_CSV,
              "--diagnostics", diagnostics, "--tbd", "", "--out", f"{out}/numbers.tex"],
             out_dir / "paper_numbers.log")

    print(f"\nDone. Outputs are in {out}/.")


if __name__ == "__main__":
    main()
