"""Regenerates tests/fixtures/test_set_hashes.json (SHA-256 of every registered test set).

Only run this for a deliberate change to the task generator or the registry. A changed hash
means every earlier result was scored on a different test set; record it in the deviations log.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from conditions import CONDITIONS, condition_config  # noqa: E402
from tasks import make_test_set  # noqa: E402

N_TEST = 2000
N_PAIRS = {"cpu_smoke": [8]}  # every other condition: the pilot's candidate loads
DEFAULT_N_PAIRS = [16, 32, 64, 96, 128]  # 96, 128: pilot stage-1 fallback loads
OUT = ROOT / "tests" / "fixtures" / "test_set_hashes.json"


def compute_hashes():
    """{'<id>:<name>': {N: sha256}} for every registered condition and candidate load."""
    hashes = {}
    for cid, (name, *_) in CONDITIONS.items():
        hashes[f"{cid}:{name}"] = {
            str(n): make_test_set(condition_config(cid, n), cid, N_TEST)[1]
            for n in N_PAIRS.get(name, DEFAULT_N_PAIRS)
        }
    return hashes


if __name__ == "__main__":
    out = {
        "_comment": "Pinned test-set SHA-256 hashes (tokens + targets), keyed by "
                    "'condition_id:name' then n_pairs. A hash change must be deliberate: "
                    "regenerate with scripts/make_test_set_hashes.py and log the deviation.",
        "n_test": N_TEST,
        "hashes": compute_hashes(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT}")
