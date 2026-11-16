"""Expand experiment configs into a run manifest, one row per run, longest runs first.

    python scripts/make_grid.py main      # E1 + E2 + E2-ctrl + E3 -> results/manifest.csv
    python scripts/make_grid.py e0        # deferred: no MQAR generator yet
    python scripts/make_grid.py uncued    # -> results/manifest_uncued.csv
    python scripts/make_grid.py rescue    # DEV-14 Narval A100 rescue -> results/manifest_rescue.csv
    python scripts/make_grid.py pilot --stage 1|1b|1c|2|2b  # -> results/manifest_pilot_s<stage>.csv

Each configs/exp/<exp>.yaml has a grid: list of blocks. A block's fixed overrides (set), the
cartesian product of its axes and its seeds give the runs. A row holds the config path and the
--set overrides; src/train.py --manifest <csv> --row R rebuilds the run from them.

Rescue (DEV-14): E2ctrla100, E3a100 and E2a100 (configs identical to E2ctrl, E3 and E2 cells
except the exp name), ordered by seed so that a partial finish leaves whole seeds.

Pilot stages: a block with a stage: key is only expanded with --stage <that stage> (compared as
strings, so 1 and "1" match). Every pilot block has one, so the pilot needs --stage. Every stage
pins its N, d_k, H and step count in pilot.yaml (stage 3 was dropped).

Needs the CPU env (torch, numpy, pyyaml): run it on the laptop and copy the manifest to results/
in the cluster checkout.
"""
import argparse
import copy
import csv
import itertools
import json
import re
import shlex
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import apply_set, load_config, run_name, yaml_load  # noqa: E402

SETS = {
    "main": ["e1", "e2", "e2ctrl", "e3"],  # E0 deferred: no MQAR generator yet
    "e0": ["e0"],
    "uncued": ["uncued"],
    "pilot": ["pilot"],
    "rescue": ["e2ctrla100", "e3a100", "e2a100"],  # DEV-14, Narval A100
}
BY_SEED = {"rescue"}  # sets whose rows are ordered by seed (after length)
# pilot: results/manifest_pilot_s<stage>.csv
DEFAULT_OUT = {"main": "results/manifest.csv", "uncued": "results/manifest_uncued.csv",
               "e0": "results/manifest_e0.csv", "rescue": "results/manifest_rescue.csv"}
FIELDS = ["row", "run_name", "exp", "config", "overrides", "est_tokens"]


def _fmt(key, value) -> str:
    """One override as a shell-quoted 'key=value' string."""
    return shlex.quote(f"{key}={json.dumps(value)}")  # JSON is valid YAML flow syntax


def check_unique(names: list[str]):
    """Raise if a run name appears twice."""
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"duplicate run names: {dupes}")


def _stage(s) -> str | None:
    """A pilot stage as a string (1 and '1' compare equal); None stays None."""
    return None if s is None else str(s)


def expand(exp: str, stage: int | str | None = None) -> list[dict]:
    """Rows for one experiment config, in grid order."""
    config = f"configs/exp/{exp}.yaml"
    exp_cfg = yaml_load((ROOT / config).read_text())
    merged = load_config(str(ROOT / config), [])
    rows = []
    for block in exp_cfg["grid"]:
        if _stage(block.get("stage", stage)) != _stage(stage):
            continue
        fixed = list(block.get("set", {}).items())
        axes = block.get("axes", {})
        for values in itertools.product(*axes.values()):
            for seed in block["seeds"]:
                items = fixed + list(zip(axes, values)) + [("run.seed", seed)]
                cfg = copy.deepcopy(merged)
                for k, v in items:
                    apply_set(cfg, f"{k}={json.dumps(v)}")
                overrides = [_fmt(k, v) for k, v in items]
                t = cfg["train"]
                rows.append({
                    "run_name": run_name(cfg),
                    "exp": cfg["run"]["exp"],
                    "config": config,
                    "overrides": " ".join(overrides),
                    "est_tokens": t["steps"] * t["batch_size"] * cfg["task"]["seq_len"],
                })
    return rows


def _seed(run_name: str) -> int:
    """The seed encoded in a run name (..._s<seed>_a<attempt>)."""
    return int(re.search(r"_s(\d+)_a\d+$", run_name).group(1))


def make_manifest(exps: list[str], stage: int | str | None = None,
                  by_seed: bool = False) -> list[dict]:
    """Manifest rows of the given exp configs, longest runs first, numbered from 0. by_seed: ties
    are ordered by seed (then config order) instead of config order."""
    rows = [r for exp in exps for r in expand(exp, stage)]
    check_unique([r["run_name"] for r in rows])
    if by_seed:
        rows.sort(key=lambda r: (-r["est_tokens"], _seed(r["run_name"])))  # stable
    else:
        rows.sort(key=lambda r: -r["est_tokens"])  # stable: ties keep config order
    for i, r in enumerate(rows):
        r["row"] = i
    return rows


def write_manifest(rows: list[dict], path: Path):
    """Write rows as a manifest CSV (FIELDS columns)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    """Parse the command line, expand the chosen sets and write the manifest."""
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+", choices=list(SETS))
    parser.add_argument("--out", help="default: results/manifest[_<set>].csv")
    parser.add_argument("--stage", choices=["1", "1b", "1c", "2", "2b"],
                        help="pilot stage (required for pilot)")
    args = parser.parse_args()
    if ("pilot" in args.sets) != (args.stage is not None):
        parser.error("--stage goes with the pilot set, and the pilot needs it")

    exps = [e for s in args.sets for e in SETS[s]]
    rows = make_manifest(exps, args.stage, by_seed=bool(BY_SEED & set(args.sets)))
    if args.out:
        out = ROOT / args.out
    elif args.sets == ["pilot"]:
        out = ROOT / f"results/manifest_pilot_s{args.stage}.csv"
    elif len(args.sets) == 1:
        out = ROOT / DEFAULT_OUT[args.sets[0]]
    else:
        out = ROOT / ("results/manifest_" + "_".join(args.sets) + ".csv")
    write_manifest(rows, out)

    counts = Counter(r["exp"] for r in rows)
    print("  ".join(f"{k} {v}" for k, v in counts.items()) + f"  total {len(rows)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
