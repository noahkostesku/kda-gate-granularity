"""scripts/run_ablation.py on a tiny CPU checkpoint (reference backend)."""
import csv
import json
from types import SimpleNamespace

import pytest

import run_ablation
from test_train import tiny_config
from train import run_name, train


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    """One trained tiny E2 run at G = 16 (checkpoint, JSON, gates) shared by the module."""
    out = tmp_path_factory.mktemp("abl")
    cfg = tiny_config(out)
    cfg["model"]["G"] = 16  # H5 needs G >= 16; 16 | d_k = 64
    cfg["run"]["exp"] = "E2"
    train(cfg)
    return out, cfg


def run_args(run_dir, **kw):
    a = dict(runs=[str(run_dir)], ckpt_dir=str(run_dir / "ckpt"), gates_dir=str(run_dir / "gates"),
             out=str(run_dir / "ablation.csv"), backend=None, exp="E2", G=[16, 32], m=[2])
    return SimpleNamespace(**{**a, **kw})


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_ablation_csv_schema_and_values(tiny_run):
    out, cfg = tiny_run
    run_ablation.cmd_run(run_args(out))
    rows = read(out / "ablation.csv")
    name = run_name(cfg)

    assert list(rows[0]) == ["run_id", "condition", "band_id", "acc_ablated", "acc_baseline"]
    assert {r["run_id"] for r in rows} == {name}
    assert sorted((r["condition"], int(r["band_id"])) for r in rows) == sorted(
        (c, b) for c in ("long", "random", "short") for b in (0, 1))
    for b in ("0", "1"):  # one intact baseline per band, shared by the three conditions
        base = {float(r["acc_baseline"]) for r in rows if r["band_id"] == b}
        assert len(base) == 1
    assert all(0 <= float(r[k]) <= 1 for r in rows for k in ("acc_ablated", "acc_baseline"))
    # baseline = the run's own test accuracy (same model, test set and reference backend)
    test = json.loads((out / f"{name}.json").read_text())["test"]["per_band"]
    for r in rows:
        assert float(r["acc_baseline"]) == pytest.approx(test[r["band_id"]]["acc"])


def test_ablation_is_deterministic_and_resumes(tiny_run, tmp_path):
    out, _ = tiny_run
    first = read(out / "ablation.csv") if (out / "ablation.csv").exists() else None
    a = run_args(out, out=str(tmp_path / "a.csv"))
    run_ablation.cmd_run(a)
    again = read(tmp_path / "a.csv")
    if first is not None:
        assert again == first  # random groups from rng([3_000_000 + seed, 0])
    run_ablation.cmd_run(a)  # resume: the run is already in the CSV, nothing is added
    assert read(tmp_path / "a.csv") == again


def test_merge_rejects_duplicate_runs(tiny_run, tmp_path):
    out, _ = tiny_run
    src = out / "ablation.csv"
    if not src.exists():
        run_ablation.cmd_run(run_args(out))
    merged = tmp_path / "merged.csv"
    run_ablation.cmd_merge(SimpleNamespace(csvs=[str(src)], out=str(merged)))
    assert read(merged) == read(src)
    with pytest.raises(ValueError, match="is in"):
        run_ablation.cmd_merge(SimpleNamespace(csvs=[str(src), str(src)], out=str(merged)))


def test_list_prints_the_runs_run_would_ablate(tiny_run, capsys):
    """list (DEV-14 copy to Narval): the same selection as run, one name per line."""
    out, cfg = tiny_run
    run_ablation.cmd_list(run_args(out))
    assert capsys.readouterr().out.split() == [run_name(cfg)]
    run_ablation.cmd_list(run_args(out, m=[4, 8]))
    assert capsys.readouterr().out == ""
    run_ablation.cmd_list(run_args(out, exp="E2a100"))  # exp must match exactly
    assert capsys.readouterr().out == ""
