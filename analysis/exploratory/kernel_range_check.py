"""
Post hoc kernel check, re-scores every run with a gate group whose mean log-decay is below -10 on the fp32 reference recurrence and compares it with the recorded accuracy
The GPU kernel was only tested down to a log-decay of -10, so this checks the recorded accuracies do not depend on it, passing if every band is within 1 point
Needs the raw run data and the model checkpoints, which are not included
"""

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from conditions import condition_id_for
from evaluate import checked_test_set, evaluate
from model import TinyLM
from tasks import VOCAB_SIZE
from train import task_config

THRESHOLD = -10.0  # mean log-decay per token of a gate group, the lowest the kernel was tested at
TOLERANCE = 0.01   # largest allowed accuracy difference per band, 1 point
FIELDS = ["run_id", "cluster", "exp", "G", "m", "seed", "min_group_mean_log_decay", "n_groups_below_threshold", "n_groups", "band_id", "n_queries", "acc_recorded", "acc_reference", "diff", "loss_recorded", "loss_reference", "status"]


def selected_runs(runs_dir: Path, gates_dir: Path) -> list[dict]:
    """Main-study runs with a gate group whose mean log-decay is below THRESHOLD, most extreme first"""

    out = []
    for path in sorted(gates_dir.glob("*/*.npz")):
        mean = np.asarray(np.load(path)["group_mean"])
        if mean.min() >= THRESHOLD:
            continue
        run = json.loads((runs_dir / path.parent.name / f"{path.stem}.json").read_text())
        if run["config"]["run"]["exp"].startswith("pilot"):
            continue
        out.append({"run": run, "min_mean": float(mean.min()), "n_below": int((mean < THRESHOLD).sum()), "n_groups": int(mean.size)})
    return sorted(out, key=lambda s: s["min_mean"])


def rescore(run: dict, ckpt_path: Path, batch_size: int) -> dict:
    """Loss and per-band accuracy of the run's final checkpoint on its test set, with the fp32 reference recurrence on CPU"""

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    m_cfg, e_cfg = cfg["model"], cfg["eval"]
    model = TinyLM(vocab_size=VOCAB_SIZE, d_model=m_cfg["d_model"], n_heads=m_cfg["n_heads"], d_k=m_cfg["head_dim"], d_v=m_cfg["head_dim"], G=m_cfg["G"], backend="reference")
    model.load_state_dict(ckpt["model"])
    task = task_config(cfg)
    batch, _, _ = checked_test_set(task, condition_id_for(task), e_cfg["test_size"], e_cfg["require_pinned_hash"])  # the same hash-checked test set the run was scored on
    return evaluate(model, batch, task.bands, batch_size, torch.device("cpu"))


def rows_for(sel: dict, res: dict | None, status: str) -> list[dict]:
    """One row per band of a selected run, the recorded values and the reference ones when res is given"""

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
        rows.append({**base, "band_id": int(b), "n_queries": rec["n_queries"], "acc_recorded": rec["acc"], "acc_reference": ref["acc"] if ref else "", "diff": ref["acc"] - rec["acc"] if ref else "", "status": status})
    return rows


def main():
    """Re-score every selected run that has a checkpoint, write the CSV and print the largest difference"""
    
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    p.add_argument("--gates", default=str(ROOT / "results" / "gates"))
    p.add_argument("--ckpt-dir", nargs="+", default=[str(Path.home() / "kda-fir-archive" / "ckpt"),
                                                    str(Path.home() / "kda-narval-archive" / "ckpt")])
    p.add_argument("--out", default=str(ROOT / "results/final/exploratory/kernel_range_check.csv"))
    a = p.parse_args()
    torch.set_num_threads(4)
    ckpt_dirs = [Path(d).expanduser() for d in a.ckpt_dir]

    rows = []
    for s in selected_runs(Path(a.runs), Path(a.gates)):
        name = s["run"]["run_name"]
        ckpt = next((d / f"{name}.pt" for d in ckpt_dirs if (d / f"{name}.pt").exists()), None)  # first folder that holds it
        if ckpt is None:
            rows += rows_for(s, None, "no checkpoint")
            print(f"{name}: no checkpoint")
            continue
        new = rows_for(s, rescore(s["run"], ckpt, 64), "re-scored")
        rows += new
        print(f"{name}: max |diff| {max(abs(r['diff']) for r in new):.5f}", flush=True)

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    scored = [r for r in rows if r["status"] == "re-scored"]
    worst = max(abs(r["diff"]) for r in scored)
    print(f"{len({r['run_id'] for r in scored})} runs re-scored, max |acc_reference - acc_recorded| = {worst:.5f}, "
          f"{'PASS' if worst <= TOLERANCE else 'FAIL'} at tolerance {TOLERANCE}")


if __name__ == "__main__":
    main()
