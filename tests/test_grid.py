"""scripts/make_grid.py: run counts per experiment, the pilot-calibrated settings (lr 3e-3,
30k steps), DEV-11 state sizes, manifest order, and that every row rebuilds a registered
condition."""
import shlex
from collections import Counter
from pathlib import Path

import pytest

import make_grid
from conditions import condition_id_for, condition_name
from train import load_config, manifest_row, task_config

ROOT = Path(__file__).resolve().parents[1]


def counts(rows):
    return Counter(r["exp"] for r in rows)


def test_main_grid_counts_match_decisions():
    rows = make_grid.make_manifest(make_grid.SETS["main"])  # E0 deferred, not in main
    assert counts(rows) == {"E1": 48, "E2": 192, "E2ctrl": 24, "E3": 48}
    assert len(rows) == 312
    assert len(rows) + len(make_grid.make_manifest(make_grid.SETS["e0"])) == 324


def test_uncued_and_pilot_counts():
    assert len(make_grid.make_manifest(make_grid.SETS["uncued"])) == 24
    stages = (None, 1, "1b", "1c", 2, "2b", 3)
    pilot = {s: make_grid.make_manifest(make_grid.SETS["pilot"], stage=s) for s in stages}
    assert {s: len(rows) for s, rows in pilot.items()} == {None: 0, 1: 3, "1b": 4, "1c": 4, 2: 24,
                                                     "2b": 4, 3: 0}
    assert [r["exp"] for r in pilot[1]] == ["pilotN64", "pilotN96", "pilotN128"]
    assert make_grid.make_manifest(["pilot"], "1") == pilot[1]  # --stage arrives as a string
    assert [r["run_name"] for r in pilot["1b"]] == [
        f"pilot1b_mtr-m4_H1dk{dk}_G{G}_lr1e-3_s0_a1" for dk in (32, 16) for G in (1, dk)]
    assert sorted(r["run_name"] for r in pilot["1c"]) == sorted(
        f"pilot1c_mtr-m4_H1dk32_G{G}_lr1e-3_s{s}_a1" for G in (1, 32) for s in (0, 1))
    assert [r["run_name"] for r in pilot[1]] == [  # done runs keep their names (d_k=64)
        f"pilotN{n}_mtr-m4_H1dk64_G1_lr1e-3_s0_a1" for n in (64, 96, 128)]


def test_main_grid_uses_pilot_calibration():
    """lr 3e-3 for every G, 30k steps (DEV-13), eval every 100, from base.yaml."""
    rows = make_grid.make_manifest(make_grid.SETS["main"] + make_grid.SETS["uncued"])
    assert len(rows) == 336
    for r in rows:
        t = load_config(str(ROOT / r["config"]), shlex.split(r["overrides"]))["train"]
        assert (t["lr"], t["steps"], t["eval_every"]) == (3e-3, 30000, 100)


def test_pilot_stage_2_and_2b():
    """Pilot stages 2 and 2b: everything pinned in pilot.yaml, 30k steps, eval every 100."""
    cells = {}
    for stage, (H, dk, lrs, Gs, seeds) in {2: (1, 32, (5e-4, 1e-3, 3e-3), {1, 32}, {0, 1, 2, 3}),
                                           "2b": (4, 16, (3e-3,), {1, 16}, {0, 1})}.items():
        for r in make_grid.make_manifest(["pilot"], stage):
            cfg = load_config(str(ROOT / r["config"]), shlex.split(r["overrides"]))
            m, t = cfg["model"], cfg["train"]
            assert (m["n_heads"], m["head_dim"], cfg["task"]["n_pairs"]) == (H, dk, 128)
            assert (t["steps"], t["eval_every"]) == (30000, 100)
            cells.setdefault(stage, set()).add((t["lr"], m["G"], cfg["run"]["seed"]))
        assert cells[stage] == {(lr, G, s) for lr in lrs for G in Gs for s in seeds}


def test_probe_rows():
    for r in make_grid.make_manifest(["pilot"], "1b") + make_grid.make_manifest(["pilot"], "1c"):
        cfg = load_config(str(ROOT / r["config"]), shlex.split(r["overrides"]))
        dk = cfg["model"]["head_dim"]
        assert cfg["task"]["n_pairs"] == 128 and cfg["train"]["lr"] == 1e-3
        assert cfg["model"]["n_heads"] == 1 and cfg["model"]["G"] in (1, dk)
        assert cfg["train"]["steps"] == (30000 if r["exp"] == "pilot1c" else 10000)
        assert cfg["train"]["eval_every"] == 100


def test_dev11_headline_state():
    """d_k=32 at H=1, G up to 32; E3 and the pilot's H=4 cells at d_k=16 (same 1,024 state)."""
    rows = make_grid.make_manifest(make_grid.SETS["main"] + make_grid.SETS["uncued"]
                                   + make_grid.SETS["e0"])
    rows += [r for s in (2, "2b") for r in make_grid.make_manifest(["pilot"], s)]
    Gs = {}
    for r in rows:
        cfg = load_config(str(ROOT / r["config"]), shlex.split(r["overrides"]))
        m = cfg["model"]
        assert m["head_dim"] % m["G"] == 0
        assert m["n_heads"] * m["head_dim"] ** 2 == 1024
        assert cfg["task"].get("kind") == "mqar" or cfg["task"]["n_pairs"] == 128
        Gs.setdefault((r["exp"], m["n_heads"], m["head_dim"]), set()).add(m["G"])
    assert Gs[("E2", 1, 32)] == {1, 2, 4, 8, 16, 32}
    assert Gs[("E3", 4, 16)] == {1, 2, 4}
    assert Gs[("pilot", 4, 16)] == {1, 16} and Gs[("pilot", 1, 32)] == {1, 32}
    assert {k for k in Gs if k[0] in ("E1", "E2ctrl", "uncued", "E0")} == {
        ("E1", 1, 32), ("E2ctrl", 1, 32), ("uncued", 1, 32), ("E0", 1, 32)}


def test_longest_runs_first_and_rows_numbered():
    rows = make_grid.make_manifest(make_grid.SETS["main"] + make_grid.SETS["e0"])
    tokens = [r["est_tokens"] for r in rows]
    assert tokens == sorted(tokens, reverse=True)
    assert [r["row"] for r in rows] == list(range(len(rows)))
    assert rows[-1]["exp"] == "E0"  # T=256/512 MQAR runs are the shortest


@pytest.mark.parametrize("sets,stage", [(["main", "uncued", "e0"], None), (["pilot"], 1),
                                        (["pilot"], "1b"), (["pilot"], "1c"), (["pilot"], 2),
                                        (["pilot"], "2b")])
def test_every_row_rebuilds_a_registered_condition(tmp_path, sets, stage):
    exps = [e for s in sets for e in make_grid.SETS[s]]
    rows = make_grid.make_manifest(exps, stage)
    path = tmp_path / "manifest.csv"
    make_grid.write_manifest(rows, path)

    seen = Counter()
    for r in rows:
        config, overrides = manifest_row(str(path), r["row"])
        cfg = load_config(config, overrides)
        assert cfg["run"]["exp"] == r["exp"]
        assert cfg["model"]["head_dim"] % cfg["model"]["G"] == 0
        if cfg["task"].get("kind") == "mqar":
            continue
        seen[condition_name(condition_id_for(task_config(cfg)))] += 1

    if sets[0] == "main":
        assert seen == {"mtr_b0": 24, "mtr_b7": 24, "mtr_m1": 48, "mtr_m2": 48,
                        "mtr_m4": 48 + 24, "mtr_m8": 48 + 24, "mtr_m4_between": 24,
                        "mtr_m4_uncued": 24}
    else:
        assert seen == {"mtr_m4": {1: 3, "1b": 4, "1c": 4, 2: 24, "2b": 4}[stage]}


# ---------------------------------------------------------------- DEV-14 rescue (Narval A100)
RESCUE_ORIGINAL = {"E3a100": "E3", "E2a100": "E2", "E2ctrla100": "E2ctrl"}


def test_rescue_counts_and_cells():
    rows = make_grid.make_manifest(make_grid.SETS["rescue"], by_seed=True)
    assert counts(rows) == {"E3a100": 48, "E2a100": 48, "E2ctrla100": 8}
    cells = {(r["exp"], cfg["model"]["n_heads"], cfg["model"]["head_dim"], cfg["model"]["G"],
              len(cfg["task"]["band_ids"]), cfg["run"]["seed"])
             for r in rows for cfg in [load_config(r["config"], shlex.split(r["overrides"]))]}
    assert {(H, dk, G, m) for e, H, dk, G, m, _ in cells if e == "E3a100"} == {
        (4, 16, G, m) for G in (1, 2, 4) for m in (4, 8)}
    assert {(H, dk, G, m) for e, H, dk, G, m, _ in cells if e == "E2a100"} == {
        (1, 32, G, m) for G in (4, 8, 16) for m in (4, 8)}
    assert {(G, s) for e, _, _, G, _, s in cells if e == "E2ctrla100"} == {
        (G, s) for G in (1, 32) for s in (4, 5, 6, 7)}


def test_rescue_configs_equal_originals_except_exp(tmp_path):
    """Every rescue run rebuilds the config of the original run with the same name after the exp,
    except run.exp; names never collide with the main grid."""
    main = make_grid.make_manifest(make_grid.SETS["main"] + make_grid.SETS["uncued"])
    rescue = make_grid.make_manifest(make_grid.SETS["rescue"], by_seed=True)
    make_grid.check_unique([r["run_name"] for r in main + rescue])
    paths = {}
    for name, rows in (("main", main), ("rescue", rescue)):
        paths[name] = tmp_path / f"{name}.csv"
        make_grid.write_manifest(rows, paths[name])
    main_row = {r["run_name"]: r["row"] for r in main}
    for r in rescue:
        orig = RESCUE_ORIGINAL[r["exp"]] + r["run_name"][len(r["exp"]):]
        cfg = load_config(*manifest_row(str(paths["rescue"]), r["row"]))
        ref = load_config(*manifest_row(str(paths["main"]), main_row[orig]))
        assert cfg["run"].pop("exp") == r["exp"]
        assert ref["run"].pop("exp") == RESCUE_ORIGINAL[r["exp"]]
        assert cfg == ref, r["run_name"]
        assert condition_id_for(task_config(cfg)) == condition_id_for(task_config(ref))


def test_rescue_rows_ordered_by_seed():
    """Rows go by seed, so a partial finish leaves whole seeds; the other sets keep config order."""
    rows = make_grid.make_manifest(make_grid.SETS["rescue"], by_seed=True)
    seeds = [load_config(r["config"], shlex.split(r["overrides"]))["run"]["seed"] for r in rows]
    assert seeds == sorted(seeds)
    assert [r["row"] for r in rows] == list(range(104))
