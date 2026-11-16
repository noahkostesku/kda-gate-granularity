"""scripts/make_rerun_manifest.py: only runs whose first attempt failed (NaN/Inf, DEV-1) are rerun,
as attempt 2 (DEV-2)."""
import json

import make_grid
import make_rerun_manifest as rerun
from train import load_config, manifest_row, run_name


def write_json(runs_dir, run_name, attempt, failed):
    path = runs_dir / f"{run_name}.json"
    path.write_text(json.dumps({"run_name": run_name, "attempt": attempt, "failed": failed}))


def test_only_failed_first_attempts_are_rerun(tmp_path):
    rows = make_grid.make_manifest(make_grid.SETS["uncued"])[:4]
    names = [r["run_name"] for r in rows]
    runs = tmp_path / "runs"
    runs.mkdir()
    write_json(runs, names[0], 1, failed=False)                  # fine
    write_json(runs, names[1], 1, failed=True)                   # NaN -> rerun
    write_json(runs, names[2], 1, failed=True)                   # already rerun
    write_json(runs, names[2].replace("_a1", "_a2"), 2, failed=True)
    # names[3]: no JSON -> missing, not attempt 2

    reruns, missing = rerun.rerun_rows(rows, rerun.attempts_by_run(runs))
    assert [r["run_name"] for r in reruns] == [names[1].replace("_a1", "_a2")]
    assert [r["run_name"] for r in missing] == [names[3]]

    out = tmp_path / "rerun.csv"
    make_grid.write_manifest(reruns, out)
    cfg = load_config(*manifest_row(str(out), 0))
    assert cfg["run"]["attempt"] == 2
    assert run_name(cfg) == reruns[0]["run_name"]
