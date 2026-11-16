"""scripts/dev15_cutoff.py: the DEV-15 cutoff record from run file names and mtimes only."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dev15_cutoff as dc  # noqa: E402

BEFORE = dc.CUTOFF_EPOCH - 3600
AFTER = dc.CUTOFF_EPOCH + 60
ALL = list(range(8))


def full_names() -> list[str]:
    """Run JSON names of every run the record looks at: H3 (both sets) and H2b (both sets)."""
    names = []
    for s in dc.SEEDS:
        for exp in ("E3", "E3a100"):
            names += [dc.run_base(exp, m, 4, 16, g, s) for g, m in dc.H3_E3]
        for exp in ("E2", "E2a100"):
            names += [dc.run_base(exp, m, 1, 32, g, s) for g, m in dc.H3_H1]
        for exp in ("E2ctrl",) + (("E2ctrla100",) if s >= 4 else ()):
            names += [dc.run_base(exp, 4, 1, 32, g, s) for g in (1, 32)]
    return [f"{n}_a1.json" for n in names]


def listing(path: Path, entries: list[tuple[float, str]]) -> Path:
    path.write_text("".join(f"{t} {n}\n" for t, n in entries))
    return path


def run(tmp_path, *listings: tuple[str, Path]) -> dict:
    out = tmp_path / "cutoff.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "dev15_cutoff.py"), "--out", str(out)]
                   + [a for label, p in listings for a in ("--listing", f"{label}={p}")],
                   check=True, capture_output=True, text=True)
    return json.loads(out.read_text())


def test_tail_manifest_is_the_52_registered_runs():
    bases = dc.tail_bases(ROOT / "results" / "manifest_tail_h100.csv")
    assert len(bases) == 52
    assert sum(b.startswith("E3_") for b in bases) == 48
    assert sorted(b for b in bases if b.startswith("E2ctrl")) == [
        dc.run_base("E2ctrl", 4, 1, 32, 32, s) for s in range(4, 8)]


def test_everything_present(tmp_path):
    rec = run(tmp_path, ("all", listing(tmp_path / "l.txt", [(BEFORE, n) for n in full_names()])))
    assert rec["cutoff"] == "2026-11-14T23:59:00-05:00"
    assert rec["h100_tail_present"] == 52 and rec["h100_tail_missing"] == []
    for h in ("h3", "h2b"):
        assert rec[h] == {"a100_complete_seeds": ALL, "h100_complete_seeds": ALL}
        assert rec["primary_by_rule"][h] == "h100"
    assert set(rec) >= {"listings", "made_by", "created"}
    assert not any(k in json.dumps(rec) for k in ("acc", "loss"))  # no metrics in the record


def test_completeness_rule_and_branches(tmp_path):
    names = full_names()
    drop = {f"{dc.run_base('E3', 8, 4, 16, 4, 0)}_a1.json",           # H3 H100 seed 0, tail -1
            f"{dc.run_base('E2a100', 4, 1, 32, 16, 1)}_a1.json",       # H3 A100 seed 1
            f"{dc.run_base('E2ctrl', 4, 1, 32, 1, 2)}_a1.json",        # H2b seed 2, both sets
            f"{dc.run_base('E2ctrla100', 4, 1, 32, 32, 6)}_a1.json"}   # H2b A100 seed 6
    rec = run(tmp_path,
              ("x", listing(tmp_path / "l.txt", [(BEFORE, n) for n in names if n not in drop])))
    assert rec["h100_tail_present"] == 51
    assert rec["h3"] == {"a100_complete_seeds": [0, 2, 3, 4, 5, 6, 7],
                         "h100_complete_seeds": ALL[1:]}
    assert rec["h2b"] == {"a100_complete_seeds": [0, 1, 3, 4, 5, 7],
                          "h100_complete_seeds": [0, 1, 3, 4, 5, 6, 7]}
    assert rec["primary_by_rule"] == {"h3": "a100", "h2b": "a100"}
    # rule order: all 52 -> H100; else A100 >= 6; else H100 >= 6; else none
    assert dc.primary(52, [], []) == "h100"
    assert dc.primary(51, ALL[:6], ALL) == "a100"
    assert dc.primary(51, ALL[:5], ALL[:6]) == "h100"
    assert dc.primary(51, ALL[:5], ALL[:5]) == "none"


def test_files_after_the_cutoff_do_not_count(tmp_path):
    late = f"{dc.run_base('E2ctrl', 4, 1, 32, 32, 7)}_a1.json"
    entries = [(AFTER if n == late else BEFORE, n) for n in full_names()]
    rec = run(tmp_path, ("nibi", listing(tmp_path / "l.txt", entries)))
    assert (rec["h100_tail_present"] == 51
            and rec["h100_tail_missing"] == [late.removesuffix("_a1.json")])
    assert rec["h2b"]["h100_complete_seeds"] == ALL[:7]
    assert rec["h2b"]["a100_complete_seeds"] == ALL      # the A100 set uses E2ctrla100 for seed 7
    assert rec["listings"][0]["after_cutoff"] == [late]


def test_failed_attempts_count_and_listings_merge(tmp_path):
    """A failed attempt still has a JSON (DEV-1/2), so any attempt counts; listings are merged."""
    names = full_names()
    a2 = f"{dc.run_base('E3', 4, 4, 16, 1, 3)}_a2.json"
    fir = [n for n in names if not n.startswith(("E3_", "E3a100", "E2a100", "E2ctrla100"))]
    nibi = [n for n in names if n.startswith("E3_") and not n.startswith(a2[:-8])] + [a2]
    narval = [n for n in names if n.startswith(("E3a100", "E2a100", "E2ctrla100"))]
    rec = run(tmp_path, *[(lab, listing(tmp_path / f"{lab}.txt", [(BEFORE, n) for n in ns]))
                          for lab, ns in (("fir", fir), ("nibi", nibi), ("narval", narval))])
    assert rec["h100_tail_present"] == 52
    assert rec["h3"]["h100_complete_seeds"] == ALL
    assert [s["label"] for s in rec["listings"]] == ["fir", "nibi", "narval"]


def test_directory_listing_never_opens_run_files(tmp_path):
    """A local runs directory is read from its entries only: unreadable JSONs still count."""
    d = tmp_path / "runs"
    d.mkdir()
    for n in full_names() + ["notes.json"]:  # notes.json: a JSON that is not a run
        p = d / n
        p.write_text("not json")
        os.utime(p, (BEFORE, BEFORE))
        p.chmod(0)
    (d / "README.txt").write_text("x")
    try:
        rec = run(tmp_path, ("fir", d))
    finally:
        for p in d.iterdir():
            p.chmod(0o644)
    assert rec["h100_tail_present"] == 52 and rec["h3"]["h100_complete_seeds"] == ALL
    assert rec["listings"][0]["other_files"] == 1


def test_bad_listing_line_is_an_error(tmp_path):
    bad = tmp_path / "l.txt"
    bad.write_text("E3_mtr-m4_H4dk16_G1_lr3e-3_s0_a1.json\n")  # no mtime
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "dev15_cutoff.py"),
                           "--listing", f"x={bad}",
                           "--out", str(tmp_path / "o.json")], capture_output=True, text=True)
    assert proc.returncode != 0 and "expected '<epoch mtime> <file name>'" in proc.stderr


def test_cutoff_is_dev17_and_matches_stats_r():
    """DEV-17: the cutoff is 2026-11-14 23:59 Toronto, the same constant in this script and
    stats.R."""
    import re
    assert dc.CUTOFF == "2026-11-14T23:59:00-05:00"
    m = re.search(r'^DEV15_CUTOFF <- "([^"]+)"', (ROOT / "analysis" / "stats.R").read_text(), re.M)
    assert m and m.group(1) == dc.CUTOFF
