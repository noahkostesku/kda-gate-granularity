"""DEV-15 cutoff record from run-JSON file names and mtimes only: no run file is ever opened.

    python scripts/dev15_cutoff.py --listing fir=results/runs/fir \
        --listing nibi=<nibi listing> --listing narval=<narval listing> \
        [--out results/dev15_cutoff.json]

A listing is either a local directory of run JSONs (names and mtimes from the directory entries, as
kept by sync_results.sh's rsync -a), or a text file with one "<mtime in epoch seconds> <file name>"
line per run JSON, made on a cluster login node with
    find <runs dir> -maxdepth 1 -name '*.json' -printf '%T@ %f\\n'
A run exists if any attempt's JSON was written by the cutoff, 2026-11-14 23:59 America/Toronto
(DEV-17). Failed runs count, as in stats.R. Later files are listed as after_cutoff and do not
count.

The record holds, per test and per hardware set, the seeds complete at the cutoff under the
completeness rule of stats.R (DEV-14, DEV-15), and the H100 tail count:
    H3   a seed is complete if all 12 runs exist: E3 cells G {1, 2, 4} x m {4, 8} (H=4, d_k=16) and
         E2 cells G {4, 8, 16} x m {4, 8} (H=1, d_k=32); A100 set = E3a100 + E2a100, H100 set =
         E3 + E2
    H2b  a seed is complete if both runs exist: E2-ctrl G=1 and G=32 (m=4); A100 set = E2ctrl seeds
         0-3 + E2ctrla100 seeds 4-7 (DEV-14), H100 set = E2ctrl seeds 0-7
    h100_tail_present  the 52 rows of results/manifest_tail_h100.csv that exist
stats.R --dev15 reads it, picks each test's primary set by the DEV-15 rule and uses exactly these
seeds.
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
CUTOFF = "2026-11-14T23:59:00-05:00"   # America/Toronto, EST (DEV-17; was 2026-11-20)
CUTOFF_EPOCH = dt.datetime.fromisoformat(CUTOFF).timestamp()
MIN_SEEDS = 6
TAIL_N = 52
SEEDS = range(8)
LR = "3e-3"
NAME = re.compile(r"^(?P<base>.+_s(?P<seed>\d+))_a(?P<attempt>\d+)\.json$")
H3_E3 = [(g, m) for g in (1, 2, 4) for m in (4, 8)]
H3_H1 = [(g, m) for g in (4, 8, 16) for m in (4, 8)]


def run_base(exp: str, m: int, H: int, d_k: int, G: int, seed: int) -> str:
    """Run name without its attempt suffix (train.run_name, DEV-2)."""
    return f"{exp}_mtr-m{m}_H{H}dk{d_k}_G{G}_lr{LR}_s{seed}"


def read_listing(source: str) -> list[tuple[float, str]]:
    """[(mtime, file name)] of the run JSONs in a directory (metadata only) or a listing file."""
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
    """Run bases (name without _a<n>) with a JSON written by the cutoff, plus a summary per
    listing."""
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
    """Seeds for which all 12 runs of the H3 comparison exist (6 E3 cells + 6 H=1 cells)."""
    return [s for s in SEEDS
            if all(run_base(e3_exp, m, 4, 16, g, s) in bases for g, m in H3_E3)
            and all(run_base(h1_exp, m, 1, 32, g, s) in bases for g, m in H3_H1)]


def h2b_complete(bases: set[str], exp_of_seed) -> list[int]:
    """Seeds for which both runs of the H2b pair exist (G = 1 and G = 32); exp_of_seed maps a
    seed to the experiment its runs belong to."""
    return [s for s in SEEDS
            if all(run_base(exp_of_seed(s), 4, 1, 32, g, s) in bases for g in (1, 32))]


def tail_bases(manifest: Path) -> list[str]:
    """Run names (without attempt suffix) of the 52 H100 tail runs, from their manifest."""
    with open(manifest, newline="") as f:
        names = [r["run_name"] for r in csv.DictReader(f)]
    bases = [n.rsplit("_a", 1)[0] for n in names]
    if len(set(bases)) != TAIL_N:
        sys.exit(f"{manifest}: {len(set(bases))} runs, expected {TAIL_N}")
    return bases


def primary(tail_present: int, a100: list, h100: list) -> str:
    """The DEV-15 rule (stats.R applies it again from this record)."""
    if tail_present == TAIL_N:
        return "h100"
    if len(a100) >= MIN_SEEDS:
        return "a100"
    if len(h100) >= MIN_SEEDS:
        return "h100"
    return "none"


def record(listings: dict[str, str], manifest: Path) -> dict:
    """The whole cutoff record: what existed at the cutoff, and the primary set the rule picks."""
    bases, summary = existing(listings)
    tail = tail_bases(manifest)
    missing = [b for b in tail if b not in bases]
    tp = TAIL_N - len(missing)
    h3 = {"a100_complete_seeds": h3_complete(bases, "E3a100", "E2a100"),
          "h100_complete_seeds": h3_complete(bases, "E3", "E2")}
    h2b = {"a100_complete_seeds": h2b_complete(bases,
                                               lambda s: "E2ctrl" if s <= 3 else "E2ctrla100"),
           "h100_complete_seeds": h2b_complete(bases, lambda s: "E2ctrl")}
    return {
        "cutoff": CUTOFF,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "made_by": "scripts/dev15_cutoff.py (file names and mtimes only; no run file opened)",
        "listings": summary,
        "h100_tail_manifest": str(manifest.relative_to(ROOT) if manifest.is_relative_to(ROOT)
                                  else manifest),
        "h100_tail_present": tp,
        "h100_tail_missing": missing,
        "h3": h3,
        "h2b": h2b,
        "primary_by_rule": {
            "h3": primary(tp, h3["a100_complete_seeds"], h3["h100_complete_seeds"]),
            "h2b": primary(tp, h2b["a100_complete_seeds"], h2b["h100_complete_seeds"])},
    }


def main():
    """Parse the command line, build the record, write it and print a summary."""
    p = argparse.ArgumentParser()
    p.add_argument("--listing", action="append", required=True, metavar="LABEL=PATH",
                   help="a runs directory or a find -printf '%%T@ %%f\\n' listing; repeat per "
                        "cluster")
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
        print(f"  {h}: A100 seeds {rec[h]['a100_complete_seeds']}, "
              f"H100 seeds {rec[h]['h100_complete_seeds']}"
              f" -> primary {rec['primary_by_rule'][h]}")
    for s in rec["listings"]:
        print(f"  listing {s['label']}: {s['run_jsons']} run JSONs, "
              f"{len(s['after_cutoff'])} after the cutoff")


if __name__ == "__main__":
    main()
