"""Attempt-2 manifest for runs that failed with NaN/Inf loss (DEV-1, DEV-2: one rerun, both kept).

    python scripts/make_rerun_manifest.py --runs results/runs/<cluster> \
        --manifest results/manifest_<cluster>.csv [--manifest ...] \
        [--out results/manifest_rerun.csv]

A run is rerun when its only JSON is attempt 1 and that attempt failed: same config and
overrides, plus run.attempt=2. A run that already has an attempt-2 JSON is never rerun again.
Manifest rows with no JSON at all (timed out, crashed, not started) are listed but not
written: resubmit those rows with --resume, they are not attempt 2. Needs the CPU env (imports
make_grid), so run it on the laptop after scripts/sync_results.sh.
"""
import argparse
import csv
import json
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_grid import write_manifest  # noqa: E402


def base_name(run_name: str) -> str:
    """Run name without its _a<attempt> suffix."""
    head, _, attempt = run_name.rpartition("_a")
    if not attempt.isdigit():
        raise ValueError(f"run name without an attempt suffix: {run_name}")
    return head


def attempts_by_run(runs_dir: Path) -> dict[str, dict[int, dict]]:
    """{run name without _a<n>: {attempt: run JSON}} for every JSON in runs_dir."""
    out = {}
    for path in sorted(runs_dir.glob("*.json")):
        r = json.loads(path.read_text())
        out.setdefault(base_name(r["run_name"]), {})[r["attempt"]] = r
    return out


def rerun_rows(manifest_rows: list[dict], attempts: dict[str, dict[int, dict]]
               ) -> tuple[list[dict], list[dict]]:
    """(attempt-2 rows to run, rows with no JSON)."""
    reruns, missing = [], []
    for row in manifest_rows:
        base = base_name(row["run_name"])
        done = attempts.get(base)
        if not done:
            missing.append(row)
        elif set(done) == {1} and done[1]["failed"]:
            reruns.append({
                **row,
                "run_name": f"{base}_a2",
                "overrides": row["overrides"] + " " + shlex.quote("run.attempt=2"),
            })
    for i, r in enumerate(reruns):
        r["row"] = i
    return reruns, missing


def main():
    """Parse the command line, list reruns and missing runs, write the rerun manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="results/runs", help="directory of per-run JSONs")
    parser.add_argument("--manifest", action="append", required=True, help="original manifest(s)")
    parser.add_argument("--out", default="results/manifest_rerun.csv")
    args = parser.parse_args()

    rows = []
    for m in args.manifest:
        with open(ROOT / m, newline="") as f:  # ROOT / an absolute path = that path
            rows.extend(csv.DictReader(f))
    reruns, missing = rerun_rows(rows, attempts_by_run(ROOT / args.runs))

    for r in reruns:
        print(f"rerun   {r['run_name']}")
    for r in missing:
        print(f"missing {r['run_name']}  (resubmit its row with --resume)")
    print(f"{len(reruns)} NaN/Inf failures to rerun as attempt 2, "
          f"{len(missing)} runs without a JSON")
    if reruns:
        out = ROOT / args.out
        write_manifest(reruns, out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
