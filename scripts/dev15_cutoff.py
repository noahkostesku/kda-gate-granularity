"""
Writes the DEV-15 cutoff record from run file names and times only, never opening a run file

-> python scripts/dev15_cutoff.py --listing fir=results/runs/fir --listing nibi=<listing> --listing narval=<listing>

A listing is a folder of run records, or a text file of "<epoch time> <file name>" lines made on a
cluster with find <runs dir> -maxdepth 1 -name '*.json' -printf '%T@ %f\\n'
The record lists, per test and per GPU type, the seeds complete at the cutoff, and stats.R --dev15
uses it to pick each test's primary data.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = "2026-11-14T23:59:00-05:00"  # Toronto time (DEV-17, was 2026-11-20)
CUTOFF_EPOCH = dt.datetime.fromisoformat(CUTOFF).timestamp()
MIN_SEEDS = 6  # fewest complete seeds a test can run on
TAIL_N = 52  # the H100 runs whose presence decides the primary data
SEEDS = range(8)
LR = "3e-3"  # the learning rate in every run name
NAME = re.compile(r"^(?P<base>.+_s(?P<seed>\d+))_a(?P<attempt>\d+)\.json$")  # run record file name
H3_E3 = [(g, m) for g in (1, 2, 4) for m in (4, 8)]  # the six four-head cells of H3
H3_H1 = [(g, m) for g in (4, 8, 16) for m in (4, 8)]  # the six one-head cells they are compared with


def run_base(exp: str, m: int, H: int, d_k: int, G: int, seed: int) -> str:
    """Run name without its attempt suffix"""

    return f"{exp}_mtr-m{m}_H{H}dk{d_k}_G{G}_lr{LR}_s{seed}"


def read_listing(source: str) -> list[tuple[float, str]]:
    """(time, file name) of every run record in a folder or a listing file"""

    path = Path(source)
    if path.is_dir():
        return [(e.stat().st_mtime, e.name) for e in os.scandir(path)
                if e.is_file() and e.name.endswith(".json")]
    out = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        mtime, _, name = line.strip().partition(" ")
        try:
            out.append((float(mtime), Path(name).name))
        except ValueError:
            sys.exit(f"{source}:{i}: expected '<epoch mtime> <file name>', got {line!r}")
    return out


def existing(listings: dict[str, str]) -> tuple[set[str], list[dict]]:
    """Runs with a record written by the cutoff, and a summary of each listing"""

    bases, summary = set(), []
    for label, source in listings.items():
        entries = read_listing(source)
        names = [(t, n) for t, n in entries if NAME.match(n)]
        late = sorted(n for t, n in names if t > CUTOFF_EPOCH)
        bases |= {NAME.match(n)["base"] for t, n in names if t <= CUTOFF_EPOCH}
        info = {"label": label, "source": str(source), "run_jsons": len(names),
                "after_cutoff": late, "other_files": len(entries) - len(names)}
        if not Path(source).is_dir():
            info["sha256"] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        summary.append(info)
    return bases, summary


def h3_complete(bases: set[str], e3_exp: str, h1_exp: str) -> list[int]:
    """Seeds with all 12 runs of the H3 comparison"""

    return [s for s in SEEDS if all(run_base(e3_exp, m, 4, 16, g, s) in bases for g, m in H3_E3) and all(run_base(h1_exp, m, 1, 32, g, s) in bases for g, m in H3_H1)]


def h2b_complete(bases: set[str], exp_of_seed) -> list[int]:
    """Seeds with both runs of the H2b pair (G = 1 and G = 32)"""
    return [s for s in SEEDS if all(run_base(exp_of_seed(s), 4, 1, 32, g, s) in bases for g in (1, 32))]


def tail_bases(manifest: Path) -> list[str]:
    """Names of the 52 H100 runs, from their manifest"""

    with open(manifest, newline="") as f:
        names = [r["run_name"] for r in csv.DictReader(f)]
    bases = [n.rsplit("_a", 1)[0] for n in names]
    if len(set(bases)) != TAIL_N:
        sys.exit(f"{manifest}: {len(set(bases))} runs, expected {TAIL_N}")
    return bases


def primary(tail_present: int, a100: list, h100: list) -> str:
    """The DEV-15 rule, H100 if all 52 runs exist, else A100, else H100, each with 6 or more seeds"""

    if tail_present == TAIL_N:
        return "h100"
    if len(a100) >= MIN_SEEDS:
        return "a100"
    if len(h100) >= MIN_SEEDS:
        return "h100"
    return "none"


def record(listings: dict[str, str], manifest: Path) -> dict:
    """The cutoff record, what existed at the cutoff and which data the rule picks"""

    bases, summary = existing(listings)
    tail = tail_bases(manifest)
    missing = [b for b in tail if b not in bases]
    tp = TAIL_N - len(missing)
    h3 = {"a100_complete_seeds": h3_complete(bases, "E3a100", "E2a100"), "h100_complete_seeds": h3_complete(bases, "E3", "E2")}
    h2b = {"a100_complete_seeds": h2b_complete(bases, lambda s: "E2ctrl" if s <= 3 else "E2ctrla100"), "h100_complete_seeds": h2b_complete(bases, lambda s: "E2ctrl")}
    return {
        "cutoff": CUTOFF,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "made_by": "scripts/dev15_cutoff.py (file names and mtimes only; no run file opened)",
        "listings": summary,
        "h100_tail_manifest": str(manifest.relative_to(ROOT) if manifest.is_relative_to(ROOT) else manifest),
        "h100_tail_present": tp,
        "h100_tail_missing": missing,
        "h3": h3,
        "h2b": h2b,
        "primary_by_rule": {
            "h3": primary(tp, h3["a100_complete_seeds"], h3["h100_complete_seeds"]),
            "h2b": primary(tp, h2b["a100_complete_seeds"], h2b["h100_complete_seeds"])},
    }


def main():
    """Parse the command line, write the record and print a summary"""

    p = argparse.ArgumentParser()
    p.add_argument("--listing", action="append", required=True, metavar="LABEL=PATH")  # one per cluster
    p.add_argument("--manifest", default=str(ROOT / "results/manifest_tail_h100.csv"))
    p.add_argument("--out", default=str(ROOT / "results/dev15_cutoff.json"))
    a = p.parse_args()
    listings = {}
    for item in a.listing:
        label, sep, path = item.partition("=")
        if not sep or not Path(path).exists():
            p.error(f"--listing {item!r}: expected LABEL=PATH to an existing directory or file")
        listings[label] = path
    rec = record(listings, Path(a.manifest).resolve())
    Path(a.out).write_text(json.dumps(rec, indent=2) + "\n")
    print(f"{a.out}: cutoff {CUTOFF}; H100 tail {rec['h100_tail_present']}/{TAIL_N}")
    for h in ("h3", "h2b"):
        print(f"  {h}: A100 seeds {rec[h]['a100_complete_seeds']}, H100 seeds {rec[h]['h100_complete_seeds']} -> primary {rec['primary_by_rule'][h]}")
    for s in rec["listings"]:
        print(f"  listing {s['label']}: {s['run_jsons']} run JSONs, {len(s['after_cutoff'])} after the cutoff")


if __name__ == "__main__":
    main()
