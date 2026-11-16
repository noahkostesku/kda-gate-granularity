"""Kernel-range check: re-score runs whose learned decays left the range the fla_chunk kernel was
tested in, on the fp32 reference recurrence (CPU), and compare with the recorded accuracies.

POST HOC, EXPLORATORY. Written 2026-11-14, after the final analysis (tag results-v1) and an
independent audit of it. Not pre-registered; no test, no verdict, outside Holm. It changes no
result: it only checks that the recorded test accuracies do not depend on the GPU kernel.

    python analysis/exploratory/kernel_range_check.py
        [--ckpt-dir ~/kda-fir-archive/ckpt ~/kda-narval-archive/ckpt]
        [--out results/final/exploratory/kernel_range_check.csv] [--time-only N]

Why. Every run trained and was scored on fla_chunk under bf16 autocast, with safe_gate off. The GPU
tolerance tests (tests/test_reference_vs_fla.py) compare fla_chunk with the reference down to a
log-decay of -10 per token; src/gates.py notes that the chunk kernel can overflow at -20. Some
runs with G >= 8 learned gate groups whose mean log-decay is below -10 (none with G <= 4).

Selection (fixed before any re-scoring). Every main-study run (pilot runs excluded) with at least
one gate group whose mean log-decay over the 256 gate sequences (`group_mean` in
results/gates/<cluster>/<run>.npz) is below THRESHOLD = -10.

Check. For each selected run: load its final checkpoint, rebuild the model with backend
"reference" (src/reference.py, fp32, no autocast), regenerate the hash-checked test set of its
condition (2,000 sequences) and score it with src/evaluate.py. The recorded value is the run
JSON's test accuracy per band (fla_chunk, bf16, H100 or A100).

Pass criterion (fixed before any re-scoring). Every band of every re-scored run has
|acc_reference - acc_recorded| <= TOLERANCE = 0.01 (1 point). For scale: the fla_recurrent
baseline of the H5 ablation differs from the recorded fla_chunk accuracy by at most 0.0011 on its
32 checkpoints, and delta is 0.0425. Checkpoints are looked up in every --ckpt-dir (local copies
of the clusters' $SCRATCH/kda/ckpt: the Fir runs, and the Narval rescue run). A run whose
checkpoint is in none of them is listed with status "no checkpoint" and is not part of the
criterion.

Also reported, not part of the criterion: the test loss (mean cross-entropy over the queries) as
recorded and on the reference, a continuous cross-check next to the accuracy counts. These two
columns were added after the first three runs had been re-scored (one of them matched its recorded
accuracy to the query); the selection and the criterion did not change, and every run was then
re-scored from scratch with this version.

Output: one row per run x band. The CSV is rewritten after every run, and runs already in it are
skipped, so an interrupted job resumes. Needs the CPU env only (torch, numpy, pyyaml); fla is
never imported.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from conditions import condition_id_for  # noqa: E402
from evaluate import checked_test_set, evaluate  # noqa: E402
from model import TinyLM  # noqa: E402
from tasks import VOCAB_SIZE  # noqa: E402
from train import task_config  # noqa: E402

THRESHOLD = -10.0   # mean log-decay per token of a gate group
TOLERANCE = 0.01    # per-band |acc_reference - acc_recorded|
FIELDS = ["run_id", "cluster", "exp", "G", "m", "seed", "min_group_mean_log_decay",
          "n_groups_below_threshold", "n_groups", "band_id", "n_queries", "acc_recorded",
          "acc_reference", "diff", "loss_recorded", "loss_reference", "status"]


def selected_runs(runs_dir: Path, gates_dir: Path) -> list[dict]:
    """Main-study runs with a gate group whose mean log-decay is below THRESHOLD, most extreme
    first."""
    out = []
    for path in sorted(gates_dir.glob("*/*.npz")):
        mean = np.asarray(np.load(path)["group_mean"])
        if mean.min() >= THRESHOLD:
            continue
        run = json.loads((runs_dir / path.parent.name / f"{path.stem}.json").read_text())
        if run["config"]["run"]["exp"].startswith("pilot"):
            continue
        out.append({"run": run, "min_mean": float(mean.min()),
                    "n_below": int((mean < THRESHOLD).sum()), "n_groups": int(mean.size)})
    return sorted(out, key=lambda s: s["min_mean"])


def rescore(run: dict, ckpt_path: Path, batch_size: int, limit: int | None = None) -> dict:
    """evaluate() result (loss, per-band accuracy) of the run's final checkpoint on its test set,
    reference backend, fp32."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if ckpt["step"] != cfg["train"]["steps"]:
        raise RuntimeError(f"{ckpt_path.name}: checkpoint at step {ckpt['step']}, not the final")
    m_cfg, e_cfg = cfg["model"], cfg["eval"]
    model = TinyLM(vocab_size=VOCAB_SIZE, d_model=m_cfg["d_model"], n_heads=m_cfg["n_heads"],
                   d_k=m_cfg["head_dim"], d_v=m_cfg["head_dim"], G=m_cfg["G"], backend="reference")
    model.load_state_dict(ckpt["model"])
    task = task_config(cfg)
    batch, sha, pinned = checked_test_set(task, condition_id_for(task), e_cfg["test_size"],
                                          e_cfg["require_pinned_hash"])
    if sha != run["test_set_sha256"] or not pinned:
        raise RuntimeError(f"{run['run_name']}: test set {sha} is not the run's "
                           f"{run['test_set_sha256']}")
    if limit is not None:
        batch = {k: v[:limit] for k, v in batch.items()}
    return evaluate(model, batch, task.bands, batch_size, torch.device("cpu"))


def rows_for(sel: dict, res: dict | None, status: str) -> list[dict]:
    """Output rows (one per band) of one selected run: recorded values, and the reference values
    when res is given."""
    run = sel["run"]
    cfg = run["config"]
    base = {"run_id": run["run_name"], "cluster": run["cluster"], "exp": cfg["run"]["exp"],
            "G": cfg["model"]["G"], "m": len(cfg["task"]["band_ids"]), "seed": run["seed"],
            "min_group_mean_log_decay": round(sel["min_mean"], 4),
            "n_groups_below_threshold": sel["n_below"], "n_groups": sel["n_groups"],
            "loss_recorded": run["test"]["loss"], "loss_reference": res["loss"] if res else ""}
    rows = []
    for b, rec in sorted(run["test"]["per_band"].items(), key=lambda kv: int(kv[0])):
        ref = res["per_band"][int(b)] if res else None
        if ref is not None and ref["n_queries"] != rec["n_queries"]:
            raise RuntimeError(f"{run['run_name']} band {b}: {ref['n_queries']} queries, "
                               f"recorded {rec['n_queries']}")
        rows.append({**base, "band_id": int(b), "n_queries": rec["n_queries"],
                     "acc_recorded": rec["acc"], "acc_reference": ref["acc"] if ref else "",
                     "diff": ref["acc"] - rec["acc"] if ref else "", "status": status})
    return rows


def write_rows(path: Path, rows: list[dict]):
    """Write the CSV via a temp file and an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main():
    """Select the runs, re-score those with a checkpoint, write the CSV and print the verdict."""
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    p.add_argument("--gates", default=str(ROOT / "results" / "gates"))
    p.add_argument("--ckpt-dir", nargs="+",
                   default=[str(Path.home() / "kda-fir-archive" / "ckpt"),
                            str(Path.home() / "kda-narval-archive" / "ckpt")])
    p.add_argument("--out",
                   default=str(ROOT / "results/final/exploratory/kernel_range_check.csv"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--time-only", type=int, metavar="N",
                   help="score the first N test sequences of one run and print a runtime estimate")
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    sel = selected_runs(Path(a.runs), Path(a.gates))
    ckpt_dirs = [Path(d).expanduser() for d in a.ckpt_dir]

    def ckpt_of(s) -> Path | None:
        """The run's final checkpoint, from the first --ckpt-dir that holds it."""
        hits = [d / f"{s['run']['run_name']}.pt" for d in ckpt_dirs]
        return next((h for h in hits if h.exists()), None)

    order = {s["run"]["run_name"]: i for i, s in enumerate(sel)}

    def save(rows):
        """Rows in selection order (most extreme run first), whatever order they were scored in."""
        rows.sort(key=lambda r: (order[r["run_id"]], int(r["band_id"])))
        write_rows(Path(a.out), rows)

    have = [s for s in sel if ckpt_of(s) is not None]
    print(f"{len(sel)} runs with a gate group mean log-decay < {THRESHOLD}; "
          f"{len(have)} checkpoints in {', '.join(map(str, ckpt_dirs))}")
    for s in sel:
        r = s["run"]
        print(f"  {r['run_name']:46s} {r['cluster']:6s} min group mean {s['min_mean']:7.2f}  "
              f"groups below: {s['n_below']:2d}/{s['n_groups']}  "
              f"{'checkpoint found' if s in have else 'NO CHECKPOINT'}")

    if a.time_only:
        s = have[0]
        start = time.time()
        rescore(s["run"], ckpt_of(s), a.batch_size, a.time_only)
        per_seq = (time.time() - start) / a.time_only
        n_test = s["run"]["config"]["eval"]["test_size"]
        print(f"{per_seq:.3f} s per sequence ({a.time_only} sequences, test-set build included): "
              f"~{per_seq * n_test / 60:.1f} min per run, "
              f"~{per_seq * n_test * len(have) / 60:.0f} min for {len(have)} runs")
        return

    out = Path(a.out)
    rows = list(csv.DictReader(open(out, newline=""))) if out.exists() else []
    done = {r["run_id"] for r in rows if r["status"] == "re-scored"}
    rows = [r for r in rows if r["run_id"] in done]
    for s in sel:
        name = s["run"]["run_name"]
        if name in done:
            continue
        if s not in have:
            rows.extend(rows_for(s, None, "no checkpoint"))
            save(rows)
            continue
        start = time.time()
        new = rows_for(s, rescore(s["run"], ckpt_of(s), a.batch_size), "re-scored")
        rows.extend(new)
        save(rows)
        print(f"{name}: max |diff| {max(abs(r['diff']) for r in new):.5f}  loss recorded "
              f"{new[0]['loss_recorded']:.4f} reference {new[0]['loss_reference']:.4f} "
              f"({time.time() - start:.0f} s)", flush=True)

    save(rows)
    scored = [r for r in rows if r["status"] == "re-scored"]
    worst = max(abs(float(r["diff"])) for r in scored)
    n_runs = len({r["run_id"] for r in scored})
    print(f"{n_runs} runs re-scored, {len(scored)} run x band rows -> {out}")
    print(f"max |acc_reference - acc_recorded| = {worst:.5f}; tolerance {TOLERANCE}: "
          f"{'PASS' if worst <= TOLERANCE else 'FAIL'}")


if __name__ == "__main__":
    main()
