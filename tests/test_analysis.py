"""analysis/: stats.R recovers an injected G effect and declares equivalence under the null;
figures.py renders on mock data. Needs Rscript (R >= 4: lme4, survival, boot, jsonlite).
The effect/null fixtures use the DEV-14 rescue mock (E3 and E2-ctrl G=32 seeds 4-7 on A100);
the completeness rule (>= 6 complete seeds) and the hardware check are tested on edited copies."""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
RSCRIPT = shutil.which("Rscript")
needs_r = pytest.mark.skipif(
    RSCRIPT is None,
    reason="Rscript not found: the analysis tests need R >= 4 with lme4, survival, boot, "
           "jsonlite")


def make_mock(data: Path, scenario: str, rescue: bool = True, tail_h100: bool = False):
    """mock_runs.py output in data (--rescue: the DEV-14 A100 runs; --tail-h100: DEV-15, both
    sets)."""
    subprocess.run([sys.executable, str(ANALYSIS / "mock_runs.py"), "--scenario", scenario,
                    "--out", str(data)] + (["--rescue"] if rescue else [])
                   + (["--tail-h100"] if tail_h100 else []),
                   check=True, capture_output=True)


def run_stats(data: Path, check: bool = True, extra: tuple = ()) -> subprocess.CompletedProcess:
    """stats.R on data/runs.csv and data/ablation.csv, writing to data/out."""
    return subprocess.run([RSCRIPT, str(ANALYSIS / "stats.R"), "--runs", str(data / "runs.csv"),
                           "--ablation", str(data / "ablation.csv"), "--out", str(data / "out"),
                           "--boot", "300", *extra], check=check, capture_output=True, text=True)


def results(data: Path) -> dict:
    res = json.loads((data / "out" / "results.json").read_text())
    res["tests_by_id"] = {t["id"]: t for t in res["tests"]}
    res["dir"] = data
    return res


def run_scenario(tmp: Path, scenario: str, rescue: bool = True) -> dict:
    """Mock data for the scenario, then stats.R on it; returns results.json plus tests_by_id."""
    data = tmp / scenario
    make_mock(data, scenario, rescue)
    run_stats(data)
    return results(data)


def edit_runs(data: Path, keep=lambda r: True, change=lambda r: r):
    """Rewrite data/runs.csv keeping the rows keep() accepts, each passed through change()."""
    with open(data / "runs.csv", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, [change(r) for r in reader if keep(r)]
    with open(data / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture(scope="module")
def effect(tmp_path_factory):
    return run_scenario(tmp_path_factory.mktemp("analysis"), "effect")


@pytest.fixture(scope="module")
def null(tmp_path_factory):
    return run_scenario(tmp_path_factory.mktemp("analysis"), "null")


def gstar(res):
    """{m: G*} from a results.json."""
    return {int(r["m"]): int(r["G_star"]) for r in res["G_star"]["table"]}


@needs_r
def test_effect_is_recovered(effect):
    h2a = effect["tests_by_id"]["H2a"]
    assert h2a["estimate"] > 0 and h2a["ci_lo"] > 0 and h2a["p_holm"] < 0.05
    assert gstar(effect) == {1: 1, 2: 2, 4: 4, 8: 8}
    v = effect["verdicts"]
    assert v["H2a"]["verdict"] == "confirmed"
    assert v["H5"]["verdict"] == "confirmed"
    assert v["H3"]["verdict"].startswith("H3b")
    assert v["H1"]["verdict"] == "confirmed"  # no G effect at m=1 in the mock


@needs_r
def test_failed_runs_are_kept(effect):
    meta = effect["meta"]
    assert meta["n_runs"] == 388 and meta["n_failed"] == 1  # 336 - 52 rerun + 104 A100 (DEV-14)
    cell = [c for c in effect["descriptives"]["cells"]
            if c["exp"] == "E2" and c["G"] == 2 and c["m"] == 8]
    assert len(cell) == 1 and cell[0]["n"] == 8 and cell[0]["n_failed"] == 1


@needs_r
def test_null_declares_equivalence(null):
    t, v = null["tests_by_id"], null["verdicts"]
    for id_ in ("H1_b0", "H1_b7", "H1_b3", "H2b", "H3"):
        assert t[id_]["pass"] is True, id_
    assert v["H1"]["verdict"] == "confirmed"
    assert v["H2b"]["verdict"] == "confirmed"
    assert v["H3"]["verdict"].startswith("H3a")
    assert gstar(null) == {1: 1, 2: 1, 4: 1, 8: 1}
    assert v["H2a"]["verdict"] == "not confirmed"
    assert v["H5"]["verdict"] == "not confirmed"


@needs_r
def test_every_test_is_tagged_and_holm_covers_eight(effect):
    tiers = {t["tier"] for t in effect["tests"]}
    assert tiers <= {"confirmatory", "secondary", "exploratory"}
    assert {"secondary", "exploratory"} <= tiers
    holm = [t for t in effect["tests"] if t["holm"]]
    assert len(holm) == 8 and all(t["tier"] == "confirmatory" for t in holm)
    assert all(t["p_holm"] >= t["p"] for t in holm)
    assert not any(t["holm"] for t in effect["tests"] if t["tier"] != "confirmatory")


@needs_r
def test_figures_render(effect):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    data = effect["dir"]
    out = data / "out" / "figures"
    proc = subprocess.run([sys.executable, str(ANALYSIS / "figures.py"),
                           "--runs", str(data / "runs.csv"),
                           "--ablation", str(data / "ablation.csv"), "--gates", str(data / "gates"),
                           "--stats", str(data / "out")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "skipped" not in proc.stdout, proc.stdout
    for name in ("e1_acc_vs_G", "e2_headline", "e3_acc_vs_HG", "h4_half_lives", "h5_ablation",
                 "ttl_curves"):
        assert (out / f"{name}.png").stat().st_size > 0, name
    assert json.loads((data / "out" / "h4_gmm.json").read_text())["tier"] == "exploratory"


# ---------------------------------------------------------------- DEV-14
@needs_r
def test_dev14_selection(effect, null):
    """H3 = E3a100 vs E2a100; H2b = H100 seeds 0-3 + A100 seeds 4-7; cross-hardware exploratory."""
    for res in (effect, null):
        t, d = res["tests_by_id"], res["dev14"]
        assert d["h3_seeds"] == list(range(8)) and d["h2b_seeds"] == list(range(8))
        assert d["h2b_hardware"] == ["H100"] * 4 + ["A100"] * 4
        assert t["H2b"]["n"] == 8 and t["H3"]["n"] == 8 and "E3a100 vs E2a100" in t["H3"]["note"]
        assert t["H2b_gpu"]["tier"] == "secondary" and t["H2b_gpu"]["n"] == 8
        for id_ in ("XHW_E2", "XHW_E2ctrl_G1"):
            assert t[id_]["tier"] == "exploratory" and not t[id_]["holm"]
        assert t["XHW_E2"]["n"] == 8 and t["XHW_E2ctrl_G1"]["n"] == 4
        assert res["verdicts"]["H3"]["n_seeds"] == 8
    # E2a100 never enters the E2 analyses: G* and H2a are the same as without the rescue runs
    assert gstar(effect) == {1: 1, 2: 2, 4: 4, 8: 8}
    assert (effect["dir"] / "out" / "tables" / "cross_hardware.csv").exists()


@needs_r
def test_dev14_without_a100_runs_h2b_h3_not_evaluated(tmp_path):
    """Registered H100-only grid (no rescue runs): H3 has no seeds, H2b has 4 pairs < 6."""
    res = run_scenario(tmp_path, "null", rescue=False)
    t, v = res["tests_by_id"], res["verdicts"]
    assert t["H3"]["method"] == "not run" and t["H3"]["n"] == 0
    assert t["H2b"]["method"] == "not run" and t["H2b"]["n"] == 4
    assert v["H3"]["verdict"] == "not evaluable" and v["H2b"]["verdict"] == "not evaluable"
    assert t["H2b_gpu"]["method"] == "not run" and t["XHW_E2"]["method"] == "not run"
    assert sum(t["holm"] for t in res["tests"]) == 8  # the family stays 8


@needs_r
@pytest.mark.parametrize("drop,evaluated", [((0, 1), True), ((0, 1, 2), False)])
def test_dev14_minimum_six_complete_seeds(tmp_path, drop, evaluated):
    """One missing run removes its seed from H3 (E2a100) and from H2b (E2ctrla100 / E2ctrl)."""
    data = tmp_path / "d"
    make_mock(data, "null")
    lost = {f"E2a100_mtr-m8_H1dk32_G16_lr3e-3_s{s}_a1" for s in drop}
    lost |= {f"E2ctrl_mtr-m4_H1dk32_G1_lr3e-3_s{s}_a1" for s in drop}
    edit_runs(data, keep=lambda r: r["run_id"] not in lost)
    run_stats(data)
    res = results(data)
    t = res["tests_by_id"]
    n = 8 - len(drop)
    assert res["dev14"]["h3_seeds"] == [s for s in range(8) if s not in drop]
    assert t["H3"]["n"] == n and t["H2b"]["n"] == n
    assert (t["H3"]["method"] != "not run") == evaluated
    assert (t["H2b"]["method"] != "not run") == evaluated


@needs_r
def test_dev14_hardware_check(tmp_path):
    """stats.R stops if a rescue run is not on an A100 or a registered run not on an H100."""
    data = tmp_path / "d"
    make_mock(data, "null")
    edit_runs(data, change=lambda r: {**r, "gpu": "NVIDIA H100 80GB HBM3"}
              if r["exp"] == "E3a100" and r["seed"] == "2" else r)
    proc = run_stats(data, check=False)
    assert proc.returncode != 0 and "wrong GPU type" in proc.stderr


# ---------------------------------------------------------------- DEV-15
HOLM_IDS = {"H1_b0", "H1_b7", "H1_b3", "H2a", "H2b", "H3", "H5_long_vs_random", "H5_long_vs_short"}
DEV15_CUTOFF = "2026-11-14T23:59:00-05:00"
ALL = list(range(8))


def rid(exp: str, m: int, G: int, seed: int) -> str:
    """Mock run_id of an E3 / E3a100 (H=4, d_k=16) or E2-ctrl (H=1, d_k=32, m=4) run."""
    hd = "H4dk16" if exp.startswith("E3") else "H1dk32"
    return f"{exp}_mtr-m{m}_{hd}_G{G}_lr3e-3_s{seed}_a1"


def write_cutoff(data: Path, tail: int, h3: tuple, h2b: tuple, cutoff: str = DEV15_CUTOFF) -> Path:
    """A DEV-15 cutoff record. h3, h2b = (A100 complete seeds, H100 complete seeds) at the
    cutoff."""
    path = data / "dev15_cutoff.json"
    path.write_text(json.dumps({
        "cutoff": cutoff, "h100_tail_present": tail,
        "h3": {"a100_complete_seeds": list(h3[0]), "h100_complete_seeds": list(h3[1])},
        "h2b": {"a100_complete_seeds": list(h2b[0]), "h100_complete_seeds": list(h2b[1])}}))
    return path


# case: (runs dropped from the both-sets mock, cutoff record (tail, h3 seeds, h2b seeds),
#        expected per test: (primary, n of the primary, {replication id: n}, all-seeds n or None))
#        all-seeds None = no seed of the primary set completed after the cutoff ("not run")
DEV15_CASES = {
    # all 52 H100 runs at the cutoff: the registered H100 tests are primary
    "h100_all": (set(), (52, (ALL, ALL), (ALL, ALL)),
                 {"H3": ("h100", 8, {"H3_rep_a100": 8}, None),
                  "H2b": ("h100", 8, {"H2b_rep_a100": 8}, None)}),
    # one H100 E3 run missing: A100 has >= 6 complete seeds, so it is primary (DEV-14)
    "a100": ({rid("E3", 8, 4, 0)}, (51, (ALL, ALL[1:]), (ALL, ALL)),
             {"H3": ("a100", 8, {"H3_rep_h100": 7}, None),
              "H2b": ("a100", 8, {"H2b_rep_h100": 8}, None)}),
    # A100 has 4 complete seeds, H100 has 6: H100 is primary
    "h100_seeds": ({rid("E3a100", 4, 1, s) for s in range(4)} | {rid("E3", 4, 1, s) for s in (0, 1)}
                   | {rid("E2ctrla100", 4, 32, s) for s in range(4, 8)}
                   | {rid("E2ctrl", 4, 32, s) for s in (4, 5)},
                   (48, (ALL[4:], ALL[2:]), (ALL[:4], [0, 1, 2, 3, 6, 7])),
                   {"H3": ("h100", 6, {"H3_rep_a100": 4}, None),
                    "H2b": ("h100", 6, {"H2b_rep_a100": 4}, None)}),
    # neither set has 6 complete seeds: not evaluated, both sets reported as replications
    "none": ({rid("E3a100", 4, 1, s) for s in range(4)} | {rid("E3", 4, 1, s) for s in (0, 1, 2)}
             | {rid("E2ctrla100", 4, 32, s) for s in range(4, 8)}
             | {rid("E2ctrl", 4, 32, s) for s in (4, 5, 6)},
             (46, (ALL[4:], ALL[3:]), (ALL[:4], [0, 1, 2, 3, 7])),
             {"H3": ("none", 0, {"H3_rep_a100": 4, "H3_rep_h100": 5}, None),
              "H2b": ("none", 0, {"H2b_rep_a100": 4, "H2b_rep_h100": 5}, None)}),
    # the rule runs per test: H3 takes A100, H2b falls through to H100
    "mixed": ({rid("E3", 8, 4, 0), rid("E2ctrl", 4, 32, 4)}
              | {rid("E2ctrla100", 4, 32, s) for s in range(4, 8)},
              (50, (ALL, ALL[1:]), (ALL[:4], [0, 1, 2, 3, 5, 6, 7])),
              {"H3": ("a100", 8, {"H3_rep_h100": 7}, None),
               "H2b": ("h100", 7, {"H2b_rep_a100": 4}, None)}),
    # all 52 exist by analysis time but only 51 did at the cutoff: late runs never become primary
    "late": (set(), (51, (ALL, ALL[1:]), (ALL, ALL)),
             {"H3": ("a100", 8, {"H3_rep_h100": 8}, None),
              "H2b": ("a100", 8, {"H2b_rep_h100": 8}, None)}),
    # seeds frozen at the cutoff: A100 seeds 6 and 7 completed later -> primary on 0-5,
    # all-seeds on 0-7
    "frozen": (set(), (50, (ALL[:6], ALL[:6]), (ALL[:6], ALL[:6])),
               {"H3": ("a100", 6, {"H3_rep_h100": 8}, 8),
                "H2b": ("a100", 6, {"H2b_rep_h100": 8}, 8)}),
}


def dev15_case(tmp_path: Path, case: str, scenario: str = "null") -> dict:
    drop, (tail, h3, h2b), _ = DEV15_CASES[case]
    data = tmp_path / case
    make_mock(data, scenario, tail_h100=True)
    edit_runs(data, keep=lambda r: r["run_id"] not in drop)
    run_stats(data, extra=("--dev15", str(write_cutoff(data, tail, h3, h2b))))
    return results(data)


def top_level(t: dict, prefix: str) -> dict:
    """{test id: n} of the H3 / H2b-level tests starting with prefix (not their TOST / LRT
    parts)."""
    return {i: x["n"] for i, x in t.items() if i.startswith(prefix) and "_TOST_" not in i
            and not i.endswith("_LRT")}


@needs_r
@pytest.mark.parametrize("case", list(DEV15_CASES))
def test_dev15_rule(tmp_path, case):
    """Every branch of the rule, for H3 and H2b; the primary uses exactly the cutoff seeds; later
    seeds go to the all-seeds sensitivity; replications and sensitivities are secondary and
    outside Holm."""
    res = dev15_case(tmp_path, case)
    t, v, d15 = res["tests_by_id"], res["verdicts"], res["dev15"]
    _, (_, h3_cut, h2b_cut), expected = DEV15_CASES[case]
    cut = {"H3": h3_cut, "H2b": h2b_cut}
    for h, (primary, n, reps, n_all) in expected.items():
        assert d15[h.lower()]["primary"] == primary and v[h]["dev15_primary"] == primary
        assert t[h]["tier"] == "confirmatory" and t[h]["holm"] is True
        assert t[h]["n"] == n
        if primary == "none":
            assert t[h]["method"] == "not run" and v[h]["verdict"] == "not evaluable"
            assert h + "_allseeds" not in t
        else:
            assert t[h]["method"] != "not run"
            label = {"H3": {"h100": "E3 vs E2 (H100", "a100": "E3a100 vs E2a100 (A100"},
                     "H2b": {"h100": "DEV-15: 0-7 H100",
                             "a100": "DEV-14: 0-3 H100, 4-7 A100"}}[h][primary]
            assert label in t[h]["note"]
            frozen = list(cut[h][0 if primary == "a100" else 1])
            assert t[h]["seeds"] == frozen and v[h]["seeds"] == frozen and v[h]["n_seeds"] == n
            a = t[h + "_allseeds"]
            assert a["tier"] == "secondary" and a["holm"] is False
            if n_all is None:
                assert a["method"] == "not run"
            else:
                assert a["method"] != "not run" and a["n"] == n_all
        assert top_level(t, h + "_rep_") == reps
        for i, n_rep in reps.items():
            assert t[i]["tier"] == "secondary" and t[i]["holm"] is False and t[i]["p_holm"] is None
            assert (t[i]["method"] == "not run") == (n_rep < 6)
    # Holm: the same 8 IDs, nothing else, in every branch
    assert {i for i, x in t.items() if x["holm"]} == HOLM_IDS
    assert set(res["meta"]["holm_family"]) == HOLM_IDS
    assert not any(x["holm"] for i, x in t.items() if "_rep" in i or "_allseeds" in i)


@needs_r
def test_dev15_frozen_seeds_change_the_estimate(tmp_path):
    """Effect mock, frozen case: the primary H3/H2b use seeds 0-5 only, the all-seeds versions
    0-7."""
    res = dev15_case(tmp_path, "frozen", scenario="effect")
    t = res["tests_by_id"]
    assert t["H3_TOST_HG4"]["n"] == 6 and t["H3_allseeds_TOST_HG4"]["n"] == 8
    assert t["H2b"]["seeds"] == ALL[:6] and t["H2b_allseeds"]["seeds"] == ALL
    assert t["H2b"]["estimate"] != t["H2b_allseeds"]["estimate"]
    assert res["dev15"]["h3"]["cutoff_seeds"]["a100"] == ALL[:6]
    assert res["dev15"]["h3"]["complete_seeds_now"]["a100"] == ALL


@needs_r
def test_dev15_h100_primary_recovers_effect(tmp_path):
    """Effect mock, all 52 H100 runs: H3 on E3 vs E2 (H100) finds the H effect; replication
    agrees."""
    res = dev15_case(tmp_path, "h100_all", scenario="effect")
    t, v = res["tests_by_id"], res["verdicts"]
    assert v["H3"]["verdict"].startswith("H3b") and t["H3_LRT"]["p"] < 0.05
    assert t["H3_rep_a100_LRT"]["p"] < 0.05 and t["H3_rep_a100_LRT"]["tier"] == "secondary"
    assert gstar(res) == {1: 1, 2: 2, 4: 4, 8: 8}  # E2 analyses untouched


@needs_r
def test_dev15_records_clusters_and_hardware(tmp_path):
    res = dev15_case(tmp_path, "h100_all")
    d15 = res["dev15"]
    assert (d15["cutoff"] == DEV15_CUTOFF and d15["h100_tail_present"] == 52
            and d15["h100_tail_in_runs"] == 52)
    assert d15["h3"]["clusters_h100"]["E3"] == "nibi"  # the tail runs (mock: DEV-15 on nibi)
    assert d15["h3"]["clusters_h100"]["E2"] == "fir,nibi"
    # dev14 record still describes the DEV-14 set; H2b_gpu stays on it
    assert res["dev14"]["h2b_hardware"] == ["H100"] * 4 + ["A100"] * 4
    assert res["tests_by_id"]["H2b_gpu"]["n"] == 8


@needs_r
@pytest.mark.parametrize("what", ["tail_missing", "seed_lost", "bad_seeds", "wrong_cutoff",
                                  "two_h100_models"])
def test_dev15_guards(tmp_path, what):
    """stats.R stops when the cutoff record and runs.csv disagree, the record is malformed, or an
    H100 comparison mixes GPU models."""
    data = tmp_path / "d"
    make_mock(data, "null", tail_h100=True)
    tail, h3, h2b, cutoff = 52, (ALL, ALL), (ALL, ALL), DEV15_CUTOFF
    if what == "tail_missing":
        edit_runs(data, keep=lambda r: r["run_id"] != rid("E3", 4, 2, 3))
    elif what == "seed_lost":
        # the record says A100 seed 3 was complete; runs.csv lacks one of its runs
        edit_runs(data, keep=lambda r: r["run_id"] != rid("E3a100", 4, 2, 3))
        tail = 51
    elif what == "bad_seeds":
        h2b = ([0, 1, 2, 2, 4, 5], ALL)
        tail = 51
    elif what == "wrong_cutoff":
        cutoff = "2026-11-21T23:59:00-05:00"
    else:
        edit_runs(data, change=lambda r: {**r, "gpu": "NVIDIA H100 PCIe"}
                  if r["run_id"] == rid("E3", 8, 1, 5) else r)
    proc = run_stats(data, check=False,
                     extra=("--dev15", str(write_cutoff(data, tail, h3, h2b, cutoff))))
    assert proc.returncode != 0 and "DEV-15" in proc.stderr, proc.stderr[-500:]


@needs_r
def test_dev15_absent_keeps_dev14(tmp_path):
    """Without --dev15, the both-sets mock is analysed exactly as DEV-14 (no dev15 record, no
    replications or sensitivities)."""
    data = tmp_path / "d"
    make_mock(data, "null", tail_h100=True)
    proc = run_stats(data)
    res = results(data)
    assert "dev15" not in res and not any("_rep_" in t["id"] or "_allseeds" in t["id"]
                                          for t in res["tests"])
    assert "E3a100 vs E2a100" in res["tests_by_id"]["H3"]["note"]
    assert "no --dev15 cutoff record" in proc.stderr


@needs_r
@pytest.mark.parametrize("case", ["h100_seeds", "mixed"])
def test_dev15_cutoff_script_matches_stats(tmp_path, case):
    """scripts/dev15_cutoff.py, given only the run file names of a mock, finds the same complete
    seeds and tail count as stats.R, and stats.R accepts its record."""
    drop = DEV15_CASES[case][0]
    data = tmp_path / case
    make_mock(data, "null", tail_h100=True)
    edit_runs(data, keep=lambda r: r["run_id"] not in drop)
    run_ids = sorted({r["run_id"] for r in csv.DictReader(open(data / "runs.csv", newline=""))})
    listing = data / "listing.txt"
    # 2025: before the cutoff
    listing.write_text("".join(f"1763000000.5 {i}.json\n" for i in run_ids))
    out = data / "dev15_cutoff.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "dev15_cutoff.py"),
                    "--listing", f"mock={listing}",
                    "--out", str(out)], check=True, capture_output=True)
    rec = json.loads(out.read_text())
    _, (tail, h3, h2b), _ = DEV15_CASES[case]
    assert rec["h100_tail_present"] == tail
    assert (rec["h3"]["a100_complete_seeds"], rec["h3"]["h100_complete_seeds"]) == (
        list(h3[0]), list(h3[1]))
    assert (rec["h2b"]["a100_complete_seeds"], rec["h2b"]["h100_complete_seeds"]) == (
        list(h2b[0]), list(h2b[1]))
    run_stats(data, extra=("--dev15", str(out)))
    d15 = results(data)["dev15"]
    for h in ("h3", "h2b"):
        assert d15[h]["primary"] == rec["primary_by_rule"][h]
        for src in ("a100", "h100"):  # same completeness rule in both
            assert d15[h]["complete_seeds_now"][src] == rec[h][f"{src}_complete_seeds"]


def test_dev15_mock_tail_rows_are_the_registered_ones(tmp_path):
    """--tail-h100 adds exactly the 52 H100 tail runs to the --rescue mock and changes nothing else;
    the tail rows equal the registered mock's rows apart from their cluster (nibi)."""
    for name, rescue, tail in (("plain", False, False), ("rescue", True, False),
                               ("both", True, True)):
        make_mock(tmp_path / name, "null", rescue=rescue, tail_h100=tail)

    def read(n):
        return list(csv.DictReader(open(tmp_path / n / "runs.csv", newline="")))

    def is_tail(r):
        return r["exp"] == "E3" or (r["exp"] == "E2ctrl" and r["G"] == "32"
                                    and int(r["seed"]) >= 4)

    plain, rescue, both = read("plain"), read("rescue"), read("both")
    assert [r for r in both if not is_tail(r)] == rescue
    tail_rows = [r for r in both if is_tail(r)]
    assert (len({r["run_id"] for r in tail_rows}) == 52
            and {r["cluster"] for r in tail_rows} == {"nibi"})
    plain_tail = [r for r in plain if is_tail(r)]
    assert [{**r, "cluster": ""} for r in tail_rows] == [{**r, "cluster": ""} for r in plain_tail]


@needs_r
def test_dev15_figures_follow_primary(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    pytest.importorskip("sklearn")
    for case, e3_drawn in (("h100_all", True), ("none", False)):
        res = dev15_case(tmp_path, case)
        data = res["dir"]
        proc = subprocess.run([sys.executable, str(ANALYSIS / "figures.py"),
                               "--runs", str(data / "runs.csv"),
                               "--ablation", str(data / "ablation.csv"),
                               "--gates", str(data / "gates"),
                               "--stats", str(data / "out")], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        assert (data / "out" / "figures" / "e3_acc_vs_HG.png").exists() == e3_drawn
        assert ("e3_acc_vs_HG: skipped" in proc.stdout) == (not e3_drawn)
        assert (data / "out" / "figures" / "e2_headline.png").stat().st_size > 0


# ---------------------------------------------------------------- DEV-16
def load_figures():
    """analysis/figures.py as a module (its imports: pandas, matplotlib, numpy)."""
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    import importlib.util
    spec = importlib.util.spec_from_file_location("figures", ANALYSIS / "figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("rows, label", [
    # the DEV-14 split: H100 seeds 0-3, A100 seeds 4-7
    ([(s, "NVIDIA H100 80GB HBM3") for s in range(4)]
     + [(s, "NVIDIA A100-SXM4-40GB") for s in range(4, 8)],
     "E2-ctrl, H2b data (m = 4; s0-3 H100; s4-7 A100)"),
    # only the H100 seeds are plotted (e.g. the interim data): the legend must not name A100 seeds
    ([(s, "NVIDIA H100 80GB HBM3") for s in range(4)], "E2-ctrl, H2b data (m = 4; s0-3 H100)"),
    # a frozen seed set with a gap, one GPU type
    ([(s, "NVIDIA H100 80GB HBM3") for s in (0, 1, 2, 3, 5, 7)],
     "E2-ctrl, H2b data (m = 4; s0-3,5,7 H100)"),
])
def test_dev16_ctrl_label_lists_plotted_seeds_per_gpu(rows, label):
    """DEV-16: the E2-ctrl legend of e2_headline is built from the plotted runs (G = 1 and 32 per
    seed)."""
    import pandas as pd
    fig = load_figures()
    ctrl = pd.DataFrame([{"seed": s, "gpu": g, "G": G} for s, g in rows for G in (1, 32)])
    assert fig.ctrl_label(ctrl) == label
