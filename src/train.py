"""Train one model and write its results.

    python src/train.py --config <yaml> [--set key=value ...] [--resume] [--stop-after N]
    python src/train.py --manifest results/manifest.csv --row R [--resume]

Config. The given config is merged onto configs/base.yaml, then the --set overrides apply (dotted
keys, YAML values, e.g. --set train.steps=20 model.G=4). A manifest row (scripts/make_grid.py)
supplies a config path and its overrides, so one row = one run of the study.

Outputs, all named after the run (see run_name):
  <run.out_dir>/<run_name>.json           everything about the run: config, code version,
                                          validation curve, test accuracy per band, timing
  <run.gates_dir>/<run_name>.npz          summary of the learned decay gates (half-lives)
  <run.gate_samples_dir>/<run_name>.npz   token-wise gate values of a few test sequences
  <run.ckpt_dir>/<run_name>.pt            checkpoint (model, optimizer, scheduler, step, history),
                                          saved every train.ckpt_every steps and at the end

--resume continues from the checkpoint. The data needs no saved random state: the batch of a step
is built from rng([seed, step]) (src/data.py), so a resumed run sees the same batches.
"""
import argparse
import copy
import csv
import importlib.metadata
import json
import math
import os
import platform
import re
import resource
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from conditions import condition_id_for, condition_name
from data import step_loader
from evaluate import evaluate, evaluate_test
from gates import export_gates, gate_stats, log_decays
from model import TinyLM, param_groups
from tasks import VOCAB_SIZE, TaskConfig, make_batch

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs" / "base.yaml"
VAL_SEED_OFFSET = 1_000_000  # validation set of seed s: rng([VAL_SEED_OFFSET + s, 0])
ADAM_BETAS = (0.9, 0.95)  # AdamW momentum terms
TRAIN_LOSS_TAIL = 50  # train_loss_final = mean of the last 50 training losses

# Failed runs and learning speed (DEV-1). A run fails only if its loss becomes NaN or infinite;
# it is then rerun once with run.attempt=2. A run still at chance (1/256: there are 256 possible
# values) at the end of its step budget is a valid result. steps_to_leave_chance = the first
# evaluation step with validation accuracy above 5/256, macro and per band: the time-to-learn
# outcome, censored at the budget (30k steps, DEV-13) for a run that never gets there.
# steps_to_80 is the same at accuracy >= 0.8.
LEAVE_CHANCE_ACC = 5 / 256
STEPS_TO_ACC = 0.8
FLA_TAG_COMMIT = {"0.6.0": "413ad2c"}  # fla-org/flash-linear-attention tag v<version>
STEADY_SKIP = 20  # first steps of a session excluded from s_per_step_steady (compile, autotune)


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads 1e-3 as a float (PyYAML's YAML 1.1 rule needs 1.0e-3)."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*)(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"))


def yaml_load(text: str):
    """yaml.safe_load, plus 1e-3-style floats."""
    return yaml.load(text, Loader=_Loader)


def deep_merge(base: dict, override: dict) -> dict:
    """Copy of base with override merged in; nested dicts merge, anything else replaces."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def apply_set(cfg: dict, item: str):
    """Apply one --set override 'a.b.c=value' in place (value parsed as YAML)."""
    key, value = item.split("=", 1)
    *parents, leaf = key.split(".")
    node = cfg
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml_load(value)


def load_config(path: str, overrides: list[str]) -> dict:
    """configs/base.yaml, merged with the config at path, then the --set overrides."""
    cfg = yaml_load(BASE_CONFIG.read_text())
    if Path(path).resolve() != BASE_CONFIG.resolve():
        cfg = deep_merge(cfg, yaml_load(Path(path).read_text()) or {})
    cfg.pop("grid", None)  # the grid axes are for scripts/make_grid.py only
    cfg.pop("lr_by_G", None)  # per-G learning rates: an option that no config uses
    for item in overrides:
        apply_set(cfg, item)
    return cfg


def manifest_row(manifest: str, row: int) -> tuple[str, list[str]]:
    """(config path, --set overrides) of one manifest row."""
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    r = rows[row]
    return str(ROOT / r["config"]), shlex.split(r["overrides"])


def task_config(cfg: dict) -> TaskConfig:
    """TaskConfig from the config's task section."""
    t = dict(cfg["task"])
    if t.pop("kind", "mtr") != "mtr":
        raise NotImplementedError("only task.kind mtr exists; the E0 MQAR generator is not "
                                  "implemented yet (configs/exp/e0.yaml)")
    if "bands" in t:
        t["bands"] = [tuple(b) for b in t["bands"]]
    return TaskConfig(**t)


def run_name(cfg: dict) -> str:
    """{exp}_{task}-m{m}_H{H}dk{d_k}_G{G}_lr{lr}_s{seed}_a{attempt} (attempt suffix: DEV-2)."""
    m, model, run = len(cfg["task"]["band_ids"]), cfg["model"], cfg["run"]
    mantissa, exponent = f"{cfg['train']['lr']:.0e}".split("e")
    lr = f"{mantissa}e{int(exponent)}"
    return (f"{run['exp']}_{run['task']}-m{m}_H{model['n_heads']}dk{model['head_dim']}"
            f"_G{model['G']}_lr{lr}_s{run['seed']}_a{run['attempt']}")


def lr_lambda(steps: int, warmup_frac: float, min_lr_frac: float):
    """Linear warmup over warmup_frac of the steps, then cosine decay to min_lr_frac."""
    warmup = max(1, round(warmup_frac * steps))

    def f(step):
        """Multiplier on the base learning rate at this step."""
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress))
    return f


def _git(*args) -> str | None:
    """Output of `git <args>` in the repo, or None if git fails (e.g. not a git checkout)."""
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_commit() -> str:
    """HEAD sha, with '-dirty' if tracked files are modified."""
    sha = _git("rev-parse", "HEAD")
    if sha is None:
        return "unknown"
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return sha + ("-dirty" if dirty else "")


def prereg_tag() -> str | None:
    """Latest prereg-* tag reachable from HEAD."""
    return _git("describe", "--tags", "--abbrev=0", "--match", "prereg-*") or None


def peak_mem_gb(device) -> float:
    """CUDA: peak allocated by torch. CPU: peak RSS of the process."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e9
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if platform.system() == "Darwin" else rss * 1024 / 1e9


def _rel(path: Path) -> str:
    """The path relative to the repo root when it is inside the repo, else unchanged."""
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def _same_run(saved: dict, cfg: dict) -> bool:
    """Configs match apart from where outputs go and how many data workers there are.

    Used on --resume: a checkpoint may only be continued with the settings it was started with.
    """
    def strip(c):
        """The config without its output folders and its data-worker count."""
        return {**c, "run": {k: v for k, v in c["run"].items() if not k.endswith("_dir")},
                "train": {k: v for k, v in c["train"].items() if k != "data_workers"}}

    return strip(saved) == strip(cfg)


def fla_commit(backend: str) -> str | None:
    """fla-core version (+ tag commit) for fla backends, from package metadata (no fla import)."""
    if not backend.startswith("fla_"):
        return None
    try:
        version = importlib.metadata.version("fla-core")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"
    commit = FLA_TAG_COMMIT.get(version)
    return f"fla-core=={version}" + (f"@{commit}" if commit else "")


def _val_acc(v: dict, band) -> float:
    """Macro val acc of a val_curve entry (band None), or one band's (nan if it had no queries)."""
    if band is None:
        return v["acc"]
    b = v["per_band"].get(band)
    return b["acc"] if b else math.nan


def leave_chance_step(val_curve: list, band=None) -> int | None:
    """First eval step with val acc > 5/256 (macro, or one band); None if never."""
    return next((v["step"] for v in val_curve if _val_acc(v, band) > LEAVE_CHANCE_ACC), None)


def steps_to_acc(val_curve: list, band=None) -> int | None:
    """First eval step with val acc >= 0.8 (macro, or one band); None if never."""
    return next((v["step"] for v in val_curve if _val_acc(v, band) >= STEPS_TO_ACC), None)


def per_band_steps(fn, val_curve: list) -> dict:
    """{band: fn(val_curve, band)} for every band seen in validation."""
    return {b: fn(val_curve, b) for b in sorted({b for v in val_curve for b in v["per_band"]})}


def save_checkpoint(path: Path, state: dict):
    """torch.save via a temp file and an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic, so a pre-empted job never leaves half a checkpoint


def train(cfg: dict, resume: bool = False, stop_after: int | None = None) -> dict | None:
    """Train one run from its config and return the result dict that is also written as JSON.

    stop_after: stop (with a checkpoint) once this many steps are done in total, without the
    final evaluations; returns None then.
    """
    task = task_config(cfg)
    condition_id = condition_id_for(task)
    m_cfg, t_cfg, e_cfg, run = cfg["model"], cfg["train"], cfg["eval"], cfg["run"]
    seed, d_k = run["seed"], m_cfg["head_dim"]
    name = run_name(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ROOT / run["ckpt_dir"] / f"{name}.pt"  # ROOT / an absolute path = that path

    # seeds the model init only; data never uses torch's or numpy's global RNG (batches come from
    # rng([seed, step]), the val set from rng([1_000_000 + seed, 0]))
    torch.manual_seed(seed)
    model = TinyLM(vocab_size=VOCAB_SIZE, d_model=m_cfg["d_model"], n_heads=m_cfg["n_heads"],
                   d_k=d_k, d_v=d_k, G=m_cfg["G"],
                   backend=m_cfg["backend"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    steps = t_cfg["steps"]
    optimizer = torch.optim.AdamW(param_groups(model, t_cfg["weight_decay"]), lr=t_cfg["lr"],
                                  betas=ADAM_BETAS)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(steps, t_cfg["warmup_frac"], t_cfg["min_lr_frac"]))
    # bf16 autocast on GPU only; the reference recurrence accumulates in fp32 either way
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    # resume: put the model, optimizer, schedule and history back as the checkpoint left them
    start_step, train_losses, val_curve, wall_before = 0, [], [], 0.0
    failed, failure_reason = False, None
    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if not _same_run(ckpt["config"], cfg):
            raise RuntimeError(f"{ckpt_path} was written with a different config")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step, train_losses, val_curve = ckpt["step"], ckpt["train_losses"], ckpt["val_curve"]
        wall_before = ckpt["wall_s"]
        failed, failure_reason = ckpt["failed"], ckpt["failure_reason"]
        print(f"resumed {name} at step {start_step} from {ckpt_path}")

    print(f"{name}: condition {condition_id} ({condition_name(condition_id)}), "
          f"{n_params:,} params, device {device}")

    start = time.time()

    def checkpoint(step):
        """Save everything needed to continue this run from `step`."""
        save_checkpoint(ckpt_path, {
            "config": cfg, "step": step, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "train_losses": train_losses, "val_curve": val_curve,
            "wall_s": wall_before + time.time() - start,
            "failed": failed, "failure_reason": failure_reason,
        })

    end = steps if stop_after is None else min(steps, stop_after)
    # DEV-5: fixed validation set, one per run seed, built once, evaluated in one pass
    val_rng = np.random.default_rng([VAL_SEED_OFFSET + seed, 0])
    val_batch = make_batch(task, e_cfg["val_size"], val_rng)
    val_batch = {**val_batch, "tokens": torch.from_numpy(val_batch["tokens"]).to(device),
                 "targets": torch.from_numpy(val_batch["targets"]).to(device)}
    loader = step_loader(task, t_cfg["batch_size"], seed, start_step, end,
                         num_workers=t_cfg["data_workers"], pin_memory=device.type == "cuda")
    batches = iter(loader)
    eval_s, n_evals = 0.0, 0  # val time this session, excluded from s_per_step
    data_wait_s, steady_start, first_step_s = 0.0, None, None
    for step in range(start_step, end):
        if failed:
            break
        if step - start_step == STEADY_SKIP:
            steady_start, steady_eval_s = time.time(), eval_s
        wait_start = time.time()
        batch = next(batches)
        data_wait_s += time.time() - wait_start
        tokens = batch["tokens"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)

        with autocast:
            _, loss = model(tokens, targets)
        # DEV-1: a NaN or infinite loss ends the run and marks it failed
        if not torch.isfinite(loss):
            failed, failure_reason = True, f"non-finite loss at step {step}"
            print(failure_reason)
            break

        # one optimizer step: gradients, clip their norm, update weights, advance the schedule
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
        optimizer.step()
        scheduler.step()
        train_losses.append(loss.item())  # syncs, so data_wait_s is real GPU idle time
        if first_step_s is None:
            first_step_s = time.time() - start

        # validation: every eval_every steps and after the last step
        if (step + 1) % t_cfg["eval_every"] == 0 or step + 1 == steps:
            eval_start = time.time()
            with autocast:
                val = evaluate(model, val_batch, task.bands, e_cfg["val_batch_size"], device)
            val_curve.append({"step": step + 1, **val})
            print(f"step {step + 1:6d}  train loss {loss.item():.4f}  val loss {val['loss']:.4f}  "
                  f"val acc {val['acc']:.3f}  ({wall_before + time.time() - start:.0f} s)")
            eval_s += time.time() - eval_start
            n_evals += 1

        if (step + 1) % t_cfg["ckpt_every"] == 0 and step + 1 < end:
            checkpoint(step + 1)

    del batches, loader  # stop prefetch workers
    # timing of this session, for the run JSON (not used by any analysis of accuracy)
    steps_done = len(train_losses)
    session_steps = steps_done - start_step
    now = time.time()
    s_per_step = (now - start - eval_s) / session_steps if session_steps else None
    steady_steps = session_steps - STEADY_SKIP
    timing = {
        "s_per_step": s_per_step,  # this session's training steps, without evals
        "s_per_step_steady": ((now - steady_start - (eval_s - steady_eval_s)) / steady_steps
                              if steady_start is not None and steady_steps > 0 else None),
        "first_step_s": first_step_s,  # process start of training to first step done
        "data_wait_s_per_step": data_wait_s / session_steps if session_steps else None,
        "data_workers": t_cfg["data_workers"],
        "eval_s_total": eval_s,  # this session
        "n_evals": n_evals,
        "eval_s_per_eval": eval_s / n_evals if n_evals else None,
        "peak_mem_gb": peak_mem_gb(device),
        "peak_rss_gb": peak_mem_gb(torch.device("cpu")),
    }
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    cluster = os.environ.get("CC_CLUSTER")  # DEV-10: set on Alliance clusters
    leave_chance = {"steps_to_leave_chance": leave_chance_step(val_curve),
                    "steps_to_leave_chance_per_band": per_band_steps(leave_chance_step, val_curve)}
    loss_tail = float(np.mean(train_losses[-TRAIN_LOSS_TAIL:])) if train_losses else None

    # --stop-after: save a checkpoint and a short "partial" summary, skip the final evaluations
    if stop_after is not None and steps_done < steps and not failed:
        checkpoint(steps_done)
        partial = ROOT / run["out_dir"] / "partial" / f"{name}.json"
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps({
            "run_name": name, "config": cfg, "steps_done": steps_done, "gpu": gpu,
            "cluster": cluster, "val_curve": val_curve, **leave_chance,
            "train_loss_last50": loss_tail, **timing}, indent=2) + "\n")
        print(f"stopped after {steps_done} steps; checkpoint {ckpt_path}; summary {partial}")
        return None
    checkpoint(steps_done)  # final checkpoint, kept for the eval-only analyses (H4, H5, PCA)
    train_s = wall_before + time.time() - start

    # final evaluations: the fixed test set, then the gate statistics on its first sequences
    with autocast:
        test, test_batch = evaluate_test(model, task, condition_id, e_cfg["test_size"],
                                         t_cfg["batch_size"], device,
                                         require_pinned=e_cfg["require_pinned_hash"])
        gate_tokens = test_batch["tokens"][:e_cfg["gate_seqs"]]
        g = log_decays(model, gate_tokens, t_cfg["batch_size"], device)
    gates = gate_stats(g, d_k, e_cfg["gate_sample_seqs"])
    meta = dict(run_id=name, n_layers=len(model.layers), n_heads=m_cfg["n_heads"], d_k=d_k,
                gate_seqs=len(g[0]))
    # the token-wise sample is large: its own file, kept out of git; summaries are committed
    samples_path = ROOT / run["gate_samples_dir"] / f"{name}.npz"
    export_gates(samples_path, {"sample": gates.pop("sample")}, **meta)
    gates_path = ROOT / run["gates_dir"] / f"{name}.npz"
    export_gates(gates_path, gates, **meta)
    print(f"test acc {test['acc']:.3f}  " + "  ".join(
        f"b{b}: {v['acc']:.3f}" for b, v in test["per_band"].items()))

    result = {
        "run_name": name,
        "config": cfg,
        "git_commit": git_commit(),
        "prereg_tag": prereg_tag(),
        "fla_commit": fla_commit(m_cfg["backend"]),
        "backend": m_cfg["backend"],
        "seed": seed,
        "attempt": run["attempt"],
        "condition_id": condition_id,
        "condition": condition_name(condition_id),
        "test_set_sha256": test["test_set_sha256"],
        "test_set_pinned": test["test_set_pinned"],
        "n_params": n_params,
        "device": str(device),
        "gpu": gpu,
        "cluster": cluster,
        "steps_done": steps_done,
        "tokens_seen": steps_done * t_cfg["batch_size"] * task.seq_len,
        "train_loss_final": loss_tail,
        "val_curve": val_curve,
        "val_acc_final": val_curve[-1]["acc"] if val_curve else None,
        "steps_to_80": steps_to_acc(val_curve),
        "steps_to_80_per_band": per_band_steps(steps_to_acc, val_curve),
        **leave_chance,
        "median_alpha": float(gates["median_alpha"]),
        "gates_file": _rel(gates_path),
        "gate_samples_file": _rel(samples_path),
        "test": test,
        "failed": failed,
        "failure_reason": failure_reason,
        "train_s": train_s,
        **timing,
        "wall_s": wall_before + time.time() - start,
    }

    out_dir = ROOT / run["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out_dir / f'{name}.json'}")
    return result


def main():
    """Parse the command line, build the config and train the run."""
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--config")
    src.add_argument("--manifest")
    parser.add_argument("--row", type=int, help="manifest row (0-based)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", action="store_true", help="continue from the run's checkpoint")
    parser.add_argument("--stop-after", type=int, help="stop with a checkpoint after N total steps")
    args = parser.parse_args()

    if os.environ.get("OMP_NUM_THREADS"):  # packed runs: cpus_per_task / K (submit_array.sh)
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if args.manifest:
        if args.row is None:
            parser.error("--manifest needs --row")
        config, overrides = manifest_row(args.manifest, args.row)
    else:
        config, overrides = args.config, []
    train(load_config(config, overrides + args.set), resume=args.resume, stop_after=args.stop_after)


if __name__ == "__main__":
    main()
