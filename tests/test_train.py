"""src/train.py: config merge and --set, run names, LR schedule, the run JSON, resume equivalence,
the failure rule (DEV-1) and the time-to-learn step metrics."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from train import deep_merge, load_config, lr_lambda, run_name, train


def tiny_config(out_dir):
    """A complete, seconds-long CPU run config (smoke-sized task, 3 steps) writing under out_dir."""
    out_dir = Path(out_dir)
    return {
        "task": {"seq_len": 128, "bands": [[10, 14], [24, 32]], "band_ids": [0, 1], "n_pairs": 8,
                 "mixture": "within", "key_cue": True},
        "model": {"d_model": 32, "n_heads": 1, "head_dim": 64, "G": 4, "backend": "reference"},
        "train": {"batch_size": 4, "steps": 3, "lr": 1.0e-3, "warmup_frac": 0.05,
                  "min_lr_frac": 0.1, "weight_decay": 0.1, "grad_clip": 1.0, "eval_every": 2,
                  "ckpt_every": 2, "data_workers": 0},
        "eval": {"val_size": 8, "val_batch_size": 8, "test_size": 8, "require_pinned_hash": False,
                 "gate_seqs": 4, "gate_sample_seqs": 2},
        "run": {"seed": 0, "attempt": 1, "out_dir": str(out_dir),
                "gates_dir": str(out_dir / "gates"),
                "gate_samples_dir": str(out_dir / "gate_samples"),
                "ckpt_dir": str(out_dir / "ckpt"), "exp": "test", "task": "mtr"},
    }


def test_lr_schedule_warmup_then_cosine_to_min():
    f = lr_lambda(steps=1000, warmup_frac=0.05, min_lr_frac=0.1)

    assert f(0) == pytest.approx(1 / 50)
    assert f(49) == pytest.approx(1.0)
    assert f(50) == pytest.approx(1.0)
    assert f(999) == pytest.approx(0.1, abs=1e-4)
    assert all(f(s) >= f(s + 1) for s in range(50, 999))


def test_run_name_format():
    cfg = tiny_config("unused")
    cfg["task"] = {"band_ids": [0, 2, 5, 7]}
    cfg["model"].update(G=8, head_dim=64)
    cfg["run"].update(exp="E2", seed=3)

    assert run_name(cfg) == "E2_mtr-m4_H1dk64_G8_lr1e-3_s3_a1"
    cfg["run"]["attempt"] = 2
    assert run_name(cfg) == "E2_mtr-m4_H1dk64_G8_lr1e-3_s3_a2"


def test_config_merge_and_set(tmp_path):
    exp = tmp_path / "exp.yaml"
    exp.write_text("task: {seq_len: 128}\nmodel: {d_model: 64}\n")

    cfg = load_config(str(exp), ["train.steps=20", "task.key_cue=false", "model.G=16",
                                 "train.lr=3e-3"])

    assert cfg["task"]["seq_len"] == 128 and cfg["task"]["band_ids"] == [0, 2, 5, 7]
    assert cfg["model"]["d_model"] == 64 and cfg["model"]["head_dim"] == 32  # DEV-11
    assert (cfg["train"]["steps"] == 20 and cfg["task"]["key_cue"] is False
            and cfg["model"]["G"] == 16)
    assert cfg["train"]["lr"] == 3e-3  # PyYAML alone would read "3e-3" as a string
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


def test_train_writes_run_json(tmp_path):
    result = train(tiny_config(tmp_path))

    path = tmp_path / f"{result['run_name']}.json"
    saved = json.loads(path.read_text())

    for key in ["config", "git_commit", "seed", "train_loss_final", "val_curve", "test",
                "condition_id", "test_set_sha256"]:
        assert key in saved

    assert saved["condition"] == "cpu_smoke"
    assert [v["step"] for v in saved["val_curve"]] == [2, 3]
    assert set(saved["test"]["per_band"]) == {"0", "1"}
    for band in saved["test"]["per_band"].values():
        assert 0.0 <= band["acc"] <= band["value_acc"] <= 1.0

    assert saved["median_alpha"] == pytest.approx(0.99, abs=0.01)
    gates = np.load(tmp_path / "gates" / f"{result['run_name']}.npz")
    assert gates["half_life"].shape == (2, 1, 64) and "sample" not in gates.files
    samples = np.load(tmp_path / "gate_samples" / f"{result['run_name']}.npz")
    assert samples["sample"].shape == (2, 2, 128, 1, 4) and samples["sample"].dtype == np.float16
    assert saved["gates_file"].endswith(".npz") and saved["gate_samples_file"].endswith(".npz")
    assert (tmp_path / "ckpt" / f"{result['run_name']}.pt").exists()


def test_resume_matches_uninterrupted_run(tmp_path):
    def cfg_for(name):
        cfg = tiny_config(tmp_path / name)
        cfg["train"].update(steps=6, ckpt_every=2, eval_every=3)
        return cfg

    full = train(cfg_for("full"))

    assert train(cfg_for("split"), stop_after=3) is None
    assert not (tmp_path / "split" / f"{full['run_name']}.json").exists()
    part = torch.load(tmp_path / "split" / "ckpt" / f"{full['run_name']}.pt", weights_only=False)
    assert part["step"] == 3 and len(part["train_losses"]) == 3

    resumed = train(cfg_for("split"), resume=True)

    def ckpt(name):
        return torch.load(tmp_path / name / "ckpt" / f"{full['run_name']}.pt", weights_only=False)

    a, b = ckpt("full"), ckpt("split")
    assert a["step"] == b["step"] == 6
    assert a["train_losses"] == b["train_losses"]
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["scheduler"] == b["scheduler"]
    assert resumed["train_loss_final"] == full["train_loss_final"]
    assert resumed["val_curve"] == full["val_curve"] and resumed["test"] == full["test"]


def test_resume_rejects_a_different_config(tmp_path):
    train(tiny_config(tmp_path), stop_after=1)
    cfg = tiny_config(tmp_path)
    cfg["train"]["weight_decay"] = 0.0  # same run name, different run
    with pytest.raises(RuntimeError, match="different config"):
        train(cfg, resume=True)


def test_chance_level_run_is_not_a_failure(tmp_path):
    """DEV-1: only NaN/Inf loss fails a run; a few steps leave val acc at chance."""
    result = train(tiny_config(tmp_path))
    assert result["val_curve"][-1]["acc"] < 5 / 256 and result["steps_to_leave_chance"] is None
    assert result["failed"] is False and result["failure_reason"] is None
    assert "steps_to_leave_chance" in result and result["attempt"] == 1


def test_steps_to_leave_chance(tmp_path, monkeypatch):
    import train as train_mod
    accs = iter([0.003, 0.019, 0.03])  # 5/256 = 0.0195: the 2nd eval is still at chance

    def fake_evaluate(model, batch, bands, batch_size, device):
        real = real_evaluate(model, batch, bands, batch_size, device)
        return {**real, "acc": next(accs)}

    real_evaluate = train_mod.evaluate
    monkeypatch.setattr(train_mod, "evaluate", fake_evaluate)
    cfg = tiny_config(tmp_path)
    cfg["train"].update(steps=3, eval_every=1)
    assert train(cfg)["steps_to_leave_chance"] == 3


def test_step_metrics_per_band(tmp_path, monkeypatch):
    """steps_to_leave_chance and steps_to_80 per band as well as macro."""
    import train as train_mod
    # (b0, b1) val acc at evals 1, 2, 3: b0 leaves chance at 1 and hits 0.8 at 2; b1 leaves at 3
    accs = iter([(0.5, 0.0), (0.9, 0.0), (0.95, 0.5)])

    def fake_evaluate(model, batch, bands, batch_size, device):
        real = real_evaluate(model, batch, bands, batch_size, device)
        a = next(accs)
        per_band = {b: {**v, "acc": a[b]} for b, v in real["per_band"].items()}
        return {**real, "acc": sum(a) / 2, "per_band": per_band}

    real_evaluate = train_mod.evaluate
    monkeypatch.setattr(train_mod, "evaluate", fake_evaluate)
    cfg = tiny_config(tmp_path)
    cfg["train"].update(steps=3, eval_every=1)
    result = train(cfg)
    assert result["steps_to_leave_chance"] == 1 and result["steps_to_80"] is None
    assert result["steps_to_leave_chance_per_band"] == {0: 1, 1: 3}
    assert result["steps_to_80_per_band"] == {0: 2, 1: None}

    saved = json.loads((tmp_path / f"{result['run_name']}.json").read_text())
    assert saved["steps_to_80_per_band"] == {"0": 2, "1": None}

    import collect
    rows = collect.collect(tmp_path)
    assert [(r["band_id"], r["steps_to_80_band"], r["steps_to_leave_chance_band"]) for r in rows] \
        == [(0, 2, 1), (1, None, 3)]
    assert {(r["steps_to_80"], r["steps_to_leave_chance"]) for r in rows} == {(None, 1)}
