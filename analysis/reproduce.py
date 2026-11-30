"""
Rebuilds every reported table, figure and exploratory output with one command, no GPU needed

-> python analysis/reproduce.py                       # writes to analysis/out/
-> python analysis/reproduce.py --out results/final   # regenerates the committed outputs in place

Steps: stats.R (every test, table and verdict), figures.py (the figures), then the exploratory
diagnostics, which need the raw run records from the data archive and are skipped without them.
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
RUNS_CSV = "results/final/runs.csv"  # one row per run and band, all 479 runs
ABLATION_CSV = "results/final/ablation.csv"  # the H5 ablation
GATES = "results/gates"  # gate summaries, for the H4 figure
RAW_RUNS = "results/runs"  # raw run records from the data archive, only for the diagnostics
DEV15 = "results/dev15_cutoff.json"  # which runs H2b and H3 use


def repo_relative(path: str) -> str:
    """A path relative to the repo root, so no machine-specific path ends up in an output"""

    full = Path(path) if os.path.isabs(path) else ROOT / path
    full = Path(os.path.abspath(full))
    return os.path.relpath(full, ROOT) if full.is_relative_to(ROOT) else str(full)


def run_step(title: str, program: str, args: list[str], log: Path):
    """Run one step from the repo root, print its output and save it to log"""

    print(f"\n# {title}\n+ {program} {shlex.join(args)}", flush=True)
    exe = {"Rscript": shutil.which("Rscript"), "python": sys.executable}[program]
    proc = subprocess.run([exe, *args], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    sys.stdout.write(proc.stdout)
    sys.stdout.flush()
    log.write_text(proc.stdout)
    if proc.returncode != 0:
        sys.exit(f"{title}: failed with exit code {proc.returncode}")


def make_runs_csv_path_relative(results_json: Path, runs_csv: str):
    """Swap the absolute runs.csv path stats.R writes into results.json for the relative one"""

    text = results_json.read_text()
    new, n = re.subn(r'("runs_csv": )"[^"\n]*"', lambda m: m.group(1) + json.dumps(runs_csv), text, count=1)
    results_json.write_text(new)


def main():
    """Parse the command line and run the three steps in order"""

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="analysis/out")
    p.add_argument("--boot", default="10000")  # bootstrap resamples, 10000 as registered
    a = p.parse_args()

    if shutil.which("Rscript") is None:
        sys.exit("Rscript not found: install R requirements (R >= 4 with lme4, survival, boot and jsonlite)")

    out = repo_relative(a.out)  # what the steps see
    out_dir = Path(out) if os.path.isabs(out) else ROOT / out  # the same folder, for this script
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = f"{out}/analysis"

    # 1. every test, verdict and table
    run_step("1/3 statistics (analysis/stats.R)", "Rscript", ["analysis/stats.R", "--runs", RUNS_CSV, "--ablation", ABLATION_CSV, "--out", stats_dir, "--boot", a.boot, "--dev15", DEV15], out_dir / "stats.log")
    make_runs_csv_path_relative(out_dir / "analysis" / "results.json", RUNS_CSV)

    # 2. the figures, from the same inputs and results.json
    run_step("2/3 figures (analysis/figures.py)", "python", ["analysis/figures.py", "--runs", RUNS_CSV, "--ablation", ABLATION_CSV, "--gates", GATES, "--stats", stats_dir], out_dir / "figures.log")

    # 3. the exploratory diagnostics, only if the raw run records are unpacked
    if any((ROOT / RAW_RUNS).glob("*/*.json")):
        run_step("3/3 exploratory diagnostics (analysis/exploratory/diagnostics.py)", "python", ["analysis/exploratory/diagnostics.py", "--out", f"{out}/exploratory"], out_dir / "diagnostics.log")

    print(f"\nOutputs are in {out}/.")


if __name__ == "__main__":
    main()
