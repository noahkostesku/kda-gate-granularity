"""H5 ablation (eval only) on the final checkpoints of the E2 runs with G in {16, 32}, m in {4, 8}.

    python scripts/run_ablation.py run --runs <runs dir> [...] --ckpt-dir <dir> --gates-dir <dir>
                                       [--out results/ablation.csv] [--backend fla_chunk|reference]
    python scripts/run_ablation.py merge results/ablation/fir.csv results/ablation/nibi.csv \
                                         [--out results/ablation.csv]
    python scripts/run_ablation.py list --runs <runs dir> [...]   # names `run` would ablate

run: selects runs from the per-run JSONs (exp E2, G in --G, m in --m; per run the attempt that
collect.py keeps; NaN/Inf-failed runs are skipped with a warning: their weights are not usable),
loads <ckpt-dir>/<run_name>.pt and the group half-lives from <gates-dir>/<run_name>.npz, rebuilds
the hash-checked test set of the run's condition, and runs gates.run_ablation: intact baseline
and the longest / random / shortest 20 % of groups per layer, each on fla_recurrent when the
backend is an fla one (gates.ablate). Writes one row per run x condition x band:
    run_id, condition {long, random, short}, band_id, acc_ablated, acc_baseline
The random condition's groups come from rng([3_000_000 + seed, 0]) (no global RNG). The CSV is
rewritten after every run, and runs already in it are skipped, so a requeued job resumes.
list: prints the run names `run` would ablate (same selection, failed runs left out), one per line,
for copying their checkpoints, JSONs and gate files to another cluster (DEV-14: Fir -> Narval).
merge: concatenates per-cluster CSVs (DEV-10: each cluster ablates its own seeds) and checks that no
run appears twice; warns if the total is not the 32 runs of prereg.md H5.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from collect import pick_attempt  # noqa: E402
from conditions import condition_id_for  # noqa: E402
from evaluate import checked_test_set  # noqa: E402
from gates import run_ablation  # noqa: E402
from model import TinyLM  # noqa: E402
from tasks import VOCAB_SIZE  # noqa: E402
from train import task_config  # noqa: E402

FIELDS = ["run_id", "condition", "band_id", "acc_ablated", "acc_baseline"]
CONDITION_NAMES = {"longest": "long", "random": "random", "shortest": "short"}
ABLATION_SEED_OFFSET = 3_000_000
SPEC_RUNS = 32  # G {16, 32} x m {4, 8} x 8 seeds


def select_runs(runs_dirs, exp="E2", G=(16, 32), m=(4, 8)) -> list[dict]:
    """Per-run JSONs of the H5 cells, one per run (the attempt collect.py keeps)."""
    attempts = {}
    for d in runs_dirs:
        for path in sorted(Path(d).glob("*.json")):
            r = json.loads(path.read_text())
            cfg = r["config"]
            if (cfg["run"]["exp"] == exp and cfg["model"]["G"] in G
                    and len(cfg["task"]["band_ids"]) in m):
                base = r["run_name"].removesuffix(f"_a{r['attempt']}")
                attempts.setdefault(base, []).append(r)
    return [pick_attempt(a) for _, a in sorted(attempts.items())]


def ablate_run(r: dict, ckpt_dir: Path, gates_dir: Path, backend: str, device) -> list[dict]:
    """ablation.csv rows (condition x band) of one run, from its final checkpoint."""
    name = r["run_name"]
    ckpt = torch.load(ckpt_dir / f"{name}.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if ckpt["step"] != cfg["train"]["steps"]:
        raise RuntimeError(f"{name}: checkpoint at step {ckpt['step']}, not the final "
                           f"{cfg['train']['steps']}")
    m_cfg, e_cfg, seed = cfg["model"], cfg["eval"], cfg["run"]["seed"]
    model = TinyLM(vocab_size=VOCAB_SIZE, d_model=m_cfg["d_model"], n_heads=m_cfg["n_heads"],
                   d_k=m_cfg["head_dim"], d_v=m_cfg["head_dim"], G=m_cfg["G"],
                   backend=backend).to(device)
    model.load_state_dict(ckpt["model"])
    task = task_config(cfg)
    batch, _, _ = checked_test_set(task, condition_id_for(task), e_cfg["test_size"],
                                   e_cfg["require_pinned_hash"])
    half_life = np.load(gates_dir / f"{name}.npz")["group_half_life"]
    rng = np.random.default_rng([ABLATION_SEED_OFFSET + seed, 0])
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    with autocast:
        res = run_ablation(model, batch, task.bands, half_life, rng, cfg["train"]["batch_size"],
                           device)
    base = res["intact"]["per_band"]
    return [{"run_id": name, "condition": CONDITION_NAMES[cond], "band_id": int(b),
             "acc_ablated": v["acc"], "acc_baseline": base[b]["acc"]}
            for cond in CONDITION_NAMES for b, v in sorted(res[cond]["per_band"].items())]


def read_rows(path: Path) -> list[dict]:
    """Rows of an ablation CSV; [] if it doesn't exist yet."""
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]):
    """Write an ablation CSV via a temp file and an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def cmd_run(a):
    """The `run` subcommand."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = a.backend or ("fla_chunk" if device.type == "cuda" else "reference")
    runs = select_runs(a.runs, a.exp, tuple(a.G), tuple(a.m))
    out = Path(a.out)
    rows = read_rows(out)
    done = {r["run_id"] for r in rows}
    print(f"{len(runs)} runs selected ({a.exp}, G {a.G}, m {a.m}), {len(done)} already in {out}; "
          f"backend {backend}, device {device}")
    for r in runs:
        name = r["run_name"]
        if r["failed"]:
            print(f"WARNING: {name} failed ({r['failure_reason']}): skipped")
            continue
        if name in done:
            continue
        new = ablate_run(r, Path(a.ckpt_dir), Path(a.gates_dir), backend, device)
        rows.extend(new)
        write_rows(out, rows)
        drops = {c: np.mean([x["acc_baseline"] - x["acc_ablated"] for x in new
                             if x["condition"] == c])
                 for c in CONDITION_NAMES.values()}
        print(f"{name}: mean drop " + "  ".join(f"{c} {d:.3f}" for c, d in drops.items()))
    print(f"{len({r['run_id'] for r in rows})} runs -> {out}")


def cmd_list(a):
    """The `list` subcommand."""
    runs = select_runs(a.runs, a.exp, tuple(a.G), tuple(a.m))
    for r in runs:
        if r["failed"]:
            print(f"WARNING: {r['run_name']} failed ({r['failure_reason']}): not listed",
                  file=sys.stderr)
        else:
            print(r["run_name"])
    print(f"{sum(not r['failed'] for r in runs)} of {len(runs)} runs listed "
          f"({a.exp}, G {a.G}, m {a.m})", file=sys.stderr)


def cmd_merge(a):
    """The `merge` subcommand."""
    rows, seen = [], {}
    for path in a.csvs:
        part = read_rows(Path(path))
        for run_id in {r["run_id"] for r in part}:
            if run_id in seen:
                raise ValueError(f"{run_id} is in {seen[run_id]} and {path}")
            seen[run_id] = path
        rows.extend(part)
    write_rows(Path(a.out), rows)
    print(f"{len(seen)} runs, {len(rows)} rows -> {a.out}")
    if len(seen) != SPEC_RUNS:
        print(f"WARNING: {len(seen)} runs, the spec's H5 has {SPEC_RUNS}")


def main():
    """Parse the command line and run the chosen subcommand."""
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    ls = sub.add_parser("list")
    for x in (r, ls):
        x.add_argument("--runs", nargs="+", required=True, help="dirs of per-run JSONs")
        x.add_argument("--exp", default="E2")
        x.add_argument("--G", type=int, nargs="+", default=[16, 32])
        x.add_argument("--m", type=int, nargs="+", default=[4, 8])
    r.add_argument("--ckpt-dir", required=True)
    r.add_argument("--gates-dir", required=True)
    r.add_argument("--out", default="results/ablation.csv")
    r.add_argument("--backend", choices=["fla_chunk", "fla_recurrent", "reference"],
                   help="default: fla_chunk on GPU (ablate() swaps in fla_recurrent), else "
                        "reference")
    mg = sub.add_parser("merge")
    mg.add_argument("csvs", nargs="+")
    mg.add_argument("--out", default="results/ablation.csv")
    a = p.parse_args()
    {"run": cmd_run, "list": cmd_list, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
