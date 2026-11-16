"""src/evaluate.py: the test set is scored only if its regenerated hash matches the pinned one."""
import pytest
import torch

import evaluate
from conditions import condition_config
from evaluate import evaluate_test, pinned_hash
from model import TinyLM

SMOKE = 8  # condition id of cpu_smoke


def tiny_model():
    torch.manual_seed(0)
    return TinyLM(d_model=32, G=4)


def test_pinned_hash_lookup():
    assert pinned_hash(SMOKE, 8, 2000) is not None
    assert pinned_hash(SMOKE, 8, 100) is None   # only full-size test sets are pinned
    assert pinned_hash(SMOKE, 16, 2000) is None


def test_evaluate_test_checks_pinned_hash():
    task = condition_config(SMOKE, 8)
    result, batch = evaluate_test(tiny_model(), task, SMOKE, 2000, 500, "cpu", require_pinned=True)

    assert result["test_set_pinned"] and result["test_set_sha256"] == pinned_hash(SMOKE, 8, 2000)
    assert set(result["per_band"]) == {0, 1}
    assert sum(v["n_queries"] for v in result["per_band"].values()) == 2000 * 8
    assert len(batch["tokens"]) == 2000


def test_evaluate_test_raises_on_hash_mismatch(monkeypatch):
    monkeypatch.setattr(evaluate, "pinned_hash", lambda *a: "0" * 64)
    with pytest.raises(RuntimeError, match="pinned"):
        evaluate_test(tiny_model(), condition_config(SMOKE, 8), SMOKE, 16, 16, "cpu")


def test_evaluate_test_unpinned():
    task = condition_config(SMOKE, 8)
    result, _ = evaluate_test(tiny_model(), task, SMOKE, 16, 16, "cpu")
    assert not result["test_set_pinned"]
    with pytest.raises(RuntimeError, match="no pinned"):
        evaluate_test(tiny_model(), task, SMOKE, 16, 16, "cpu", require_pinned=True)
