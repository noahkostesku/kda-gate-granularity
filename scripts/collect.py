"""Merge per-run JSONs into results/runs.csv, one row per run x band (columns: FIELDS).

    python scripts/collect.py [--runs results/runs [results/runs/<cluster> ...]]
                              [--out results/runs.csv]

Attempts of a run (<name>_a1, _a2, ...) are merged: the last attempt that did not fail, or the
last attempt if all failed; n_attempts counts the JSONs found. Several --runs dirs (one per
cluster, from scripts/sync_results.sh) are merged, and a run name in two dirs is an error.
Prints runs per (cluster, gpu) and warns if a seed spans two (cluster, gpu) or the pilot spans
two clusters (DEV-10: every comparison paired by seed stays on one GPU type). The DEV-14 rescue
experiments (E3a100, E2a100, E2ctrla100) are checked per experiment instead: each on one
(cluster, gpu), an A100.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FIELDS = ["run_id", "exp", "git_sha", "prereg_tag", "fla_commit", "backend", "H", "d_k", "G", "m",
          "mixture", "key_cue", "band_id", "lag_lo", "lag_hi", "load_N", "seed", "lr", "steps",
          "tokens_seen", "test_acc", "n_queries", "val_acc_final", "train_loss_final",
          "steps_to_80", "steps_to_80_band", "steps_to_leave_chance", "steps_to_leave_chance_band",
          "median_alpha", "failed", "failure_reason", "wall_s", "gpu", "cluster", "peak_mem_gb",
          "n_attempts"]


def rows_for_run(r: dict, n_attempts: int = 1) -> list[dict]:
    """runs.csv rows (one per band) of one run JSON."""
    cfg = r["config"]
    task, model, train = cfg["task"], cfg["model"], cfg["train"]
    run = {
        "run_id": r["run_name"],
        "exp": cfg["run"]["exp"],
        "git_sha": r["git_commit"],
        "prereg_tag": r["prereg_tag"],
        "fla_commit": r["fla_commit"],
        "backend": r["backend"],
        "H": model["n_heads"],
        "d_k": model["head_dim"],
        "G": model["G"],
        "m": len(task["band_ids"]),
        "mixture": task["mixture"],
        "key_cue": task["key_cue"],
        "load_N": task["n_pairs"],
        "seed": r["seed"],
        "lr": train["lr"],
        "steps": train["steps"],
        "tokens_seen": r["tokens_seen"],
        "val_acc_final": r["val_acc_final"],
        "train_loss_final": r["train_loss_final"],
        "steps_to_80": r["steps_to_80"],
        "steps_to_leave_chance": r["steps_to_leave_chance"],
        "median_alpha": r["median_alpha"],
        "failed": r["failed"],
        "failure_reason": r["failure_reason"],
        "wall_s": r["wall_s"],
        "gpu": r["gpu"],
        "cluster": r["cluster"],
        "peak_mem_gb": r["peak_mem_gb"],
        "n_attempts": n_attempts,
    }
    to_80, leave = r["steps_to_80_per_band"], r["steps_to_leave_chance_per_band"]
    return [{**run, "band_id": int(b), "lag_lo": v["lag_lo"], "lag_hi": v["lag_hi"],
             "test_acc": v["acc"], "n_queries": v["n_queries"],
             "steps_to_80_band": to_80.get(str(b)), "steps_to_leave_chance_band": leave.get(str(b))}
            for b, v in sorted(r["test"]["per_band"].items(), key=lambda kv: int(kv[0]))]


def pick_attempt(attempts: list[dict]) -> dict:
    """The attempt runs.csv uses (DEV-2): the last one that did not fail, else the last one."""
    attempts = sorted(attempts, key=lambda r: r["attempt"])
    valid = [r for r in attempts if not r["failed"]]
    return (valid or attempts)[-1]


def collect(*runs_dirs: Path) -> list[dict]:
    """runs.csv rows of every run JSON in runs_dirs; a run name in two dirs is an error."""
    runs, seen = {}, {}
    for runs_dir in runs_dirs:
        for path in sorted(Path(runs_dir).glob("*.json")):
            r = json.loads(path.read_text())
            if r["run_name"] in seen:
                raise ValueError(f"{r['run_name']} is in {seen[r['run_name']]} and {runs_dir}")
            seen[r["run_name"]] = runs_dir
            base = r["run_name"].removesuffix(f"_a{r['attempt']}")
            runs.setdefault(base, []).append(r)
    rows = []
    for base in sorted(runs):
        rows.extend(rows_for_run(pick_attempt(runs[base]), len(runs[base])))
    return rows


RESCUE_EXPS = ("E3a100", "E2a100", "E2ctrla100")  # DEV-14: Narval A100, outside the seed split


def hardware_report(rows: list[dict]) -> list[str]:
    """Runs per (cluster, gpu) and git_sha per exp; warnings for seeds split across hardware."""
    runs = list({r["run_id"]: r for r in rows}.values())
    hw = Counter((r["cluster"], r["gpu"]) for r in runs)
    sha = Counter((r["exp"], r["git_sha"]) for r in runs)
    lines = [f"  {c} / {g}: {n} runs" for (c, g), n in sorted(hw.items(), key=str)]
    lines += [f"  {e} @ {s}: {n} runs" for (e, s), n in sorted(sha.items(), key=str)]
    spans = {}  # one (cluster, gpu) per seed, and per rescue exp; the pilot: one cluster
    for r in runs:
        if r["exp"].startswith("pilot"):
            spans.setdefault("pilot", set()).add(r["cluster"])
        elif r["exp"] in RESCUE_EXPS:
            spans.setdefault(f"{r['exp']} (DEV-14)", set()).add((r["cluster"], r["gpu"]))
        else:
            spans.setdefault(f"seed {r['seed']}", set()).add((r["cluster"], r["gpu"]))
    lines += [f"WARNING: {k} spans {sorted(v, key=str)}" for k, v in spans.items() if len(v) > 1]
    lines += [f"WARNING: {e} (DEV-14) on {g!r}, not an A100"
              for e, g in sorted({(r["exp"], r["gpu"]) for r in runs
                                  if r["exp"] in RESCUE_EXPS and "A100" not in str(r["gpu"])})]
    return lines


def main():
    """Parse the command line, write runs.csv and print the hardware report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["results/runs"])
    parser.add_argument("--out", default="results/runs.csv")
    args = parser.parse_args()

    rows = collect(*(ROOT / d for d in args.runs))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    # print the path relative to the repo, so the log holds no machine-specific path
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"{len({r['run_id'] for r in rows})} runs, {len(rows)} rows -> {shown}")
    print("\n".join(hardware_report(rows)))


if __name__ == "__main__":
    main()
