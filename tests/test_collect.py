"""scripts/collect.py: run JSONs -> runs.csv (one row per run x band, attempt choice DEV-2,
key_cue and cluster columns)."""
import csv
import json

import pytest

import collect
from test_train import tiny_config
from train import train


def test_collect_one_row_per_run_and_band(tmp_path):
    for G in (1, 4):
        cfg = tiny_config(tmp_path)
        cfg["model"]["G"] = G
        train(cfg)

    rows = collect.collect(tmp_path)
    assert len(rows) == 4
    assert [(r["G"], r["band_id"]) for r in rows] == [(1, 0), (1, 1), (4, 0), (4, 1)]
    assert all(set(r) == set(collect.FIELDS) for r in rows)

    r = rows[2]
    assert r["run_id"] == "test_mtr-m2_H1dk64_G4_lr1e-3_s0_a1" and r["n_attempts"] == 1
    assert (r["exp"], r["m"], r["load_N"], r["H"], r["d_k"], r["steps"]) == ("test", 2, 8, 1, 64, 3)
    assert (r["lag_lo"], r["lag_hi"], r["n_queries"]) == (10, 14, 32)
    assert r["tokens_seen"] == 3 * 4 * 128 and r["failed"] in (True, False)
    assert all(r["key_cue"] is True for r in rows)

    out = tmp_path / "runs.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=collect.FIELDS)
        w.writeheader()
        w.writerows(rows)
    assert next(csv.reader(open(out))) == collect.FIELDS


def test_collect_uses_last_valid_attempt(tmp_path):
    for attempt in (1, 2):
        cfg = tiny_config(tmp_path)
        cfg["run"]["attempt"] = attempt
        train(cfg)
    a1, a2 = (tmp_path / f"test_mtr-m2_H1dk64_G4_lr1e-3_s0_a{a}.json" for a in (1, 2))

    def mark_failed(path):
        r = json.loads(path.read_text())
        r.update(failed=True, failure_reason="non-finite loss at step 1")
        path.write_text(json.dumps(r))

    rows = collect.collect(tmp_path)  # both valid: the last attempt
    assert {r["run_id"] for r in rows} == {a2.stem} and {r["n_attempts"] for r in rows} == {2}

    mark_failed(a2)  # last attempt failed: fall back to the last valid one
    rows = collect.collect(tmp_path)
    assert {r["run_id"] for r in rows} == {a1.stem} and not rows[0]["failed"]

    mark_failed(a1)  # both failed: keep the last one, counted as failed
    rows = collect.collect(tmp_path)
    assert ({r["run_id"] for r in rows} == {a2.stem} and rows[0]["failed"]
            and rows[0]["n_attempts"] == 2)


def test_collect_merges_cluster_dirs(tmp_path, monkeypatch):
    for cluster, seed in (("fir", 0), ("nibi", 1)):
        monkeypatch.setenv("CC_CLUSTER", cluster)
        cfg = tiny_config(tmp_path / cluster)
        cfg["run"]["seed"] = seed
        train(cfg)
    rows = collect.collect(tmp_path / "fir", tmp_path / "nibi")
    assert {(r["seed"], r["cluster"]) for r in rows} == {(0, "fir"), (1, "nibi")}
    assert not [line for line in collect.hardware_report(rows) if line.startswith("WARNING")]

    # seed 1 also on fir: a run name in two dirs is an error
    path = next((tmp_path / "nibi").glob("*.json"))
    (tmp_path / "fir" / path.name).write_text(path.read_text())
    with pytest.raises(ValueError, match="is in"):
        collect.collect(tmp_path / "fir", tmp_path / "nibi")

    # one seed on two GPU types (different run names): warned
    (tmp_path / "fir" / path.name).unlink()
    r = json.loads(path.read_text())
    r.update(run_name=r["run_name"].replace("_G4_", "_G1_"), cluster="narval", gpu="A100")
    (tmp_path / "nibi" / "other.json").write_text(json.dumps(r))
    rows = collect.collect(tmp_path / "fir", tmp_path / "nibi")
    warnings = [line for line in collect.hardware_report(rows)
                if line.startswith("WARNING")]
    assert len(warnings) == 1 and "seed 1" in warnings[0]


def test_hardware_report_dev14_rescue():
    """DEV-14: rescue exps sit on one A100 cluster beside the H100 seeds without a warning; a
    rescue exp on two clusters or on a non-A100 GPU is warned."""
    def run(exp, seed, cluster, gpu, G=4):
        return {"run_id": f"{exp}_G{G}_s{seed}", "exp": exp, "seed": seed, "cluster": cluster,
                "gpu": gpu, "git_sha": "x"}
    h100, a100 = "NVIDIA H100 80GB HBM3", "NVIDIA A100-SXM4-40GB"
    rows = [run("E2", s, "fir", h100) for s in range(8)]
    rows += [run(e, s, "narval", a100) for e in collect.RESCUE_EXPS for s in range(4, 8)]
    assert not [x for x in collect.hardware_report(rows) if x.startswith("WARNING")]

    rows += [run("E3a100", 0, "rorqual", a100), run("E2a100", 0, "narval", h100, G=8)]
    warnings = [x for x in collect.hardware_report(rows) if x.startswith("WARNING")]
    assert len(warnings) == 3
    assert any("E3a100 (DEV-14) spans" in w for w in warnings)
    assert any("E2a100 (DEV-14) spans" in w for w in warnings)
    assert any("not an A100" in w and "E2a100" in w for w in warnings)
