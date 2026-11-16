"""Scoring a model on the recall task.

Accuracy is measured only at the query positions, where the model has to produce a stored value.
It is reported per lag band and as the plain average over the bands present ("macro" accuracy).

The test set is fixed. It is regenerated from its seed, and its SHA-256 hash is compared with a
pinned hash before a run is scored, so every run is scored on exactly the same data.

Used by train.py (validation every eval_every steps, the test set at the end), gates.py and
scripts/run_ablation.py.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from conditions import condition_name
from tasks import IGNORE_INDEX, VALUE_MAX, VALUE_MIN, TaskConfig, make_test_set

# The pre-registered test-set hashes. Training reads the file the tests check, on purpose: one
# pinned copy, so a run can never be scored on a test set the tests don't know.
HASH_FILE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "test_set_hashes.json"


@torch.no_grad()
def evaluate(model, batch: dict, bands: list, batch_size: int, device) -> dict:
    """Accuracy at the scored positions of a fixed batch (a dict from make_batch; tokens and
    targets may already be torch tensors on the device).

    acc        the primary measure: the top-scoring token over the whole vocabulary is the
               right value
    value_acc  a diagnostic: the top-scoring token among the value tokens only (1057-1312)
    Both are given per band and macro-averaged over the bands present. loss is the mean
    cross-entropy over the scored positions. The model's train/eval mode is restored at the end.
    """
    was_training = model.training
    model.eval()

    tokens, targets, band_id = batch["tokens"], batch["targets"], batch["band_id"]
    correct, value_correct, bands_seen = [], [], []
    loss_sum, n_scored = 0.0, 0

    for start in range(0, len(tokens), batch_size):
        tok = torch.as_tensor(tokens[start:start + batch_size]).to(device)
        tgt = torch.as_tensor(targets[start:start + batch_size]).to(device)
        logits = model(tok).float()

        # keep the query positions only (every other position has target IGNORE_INDEX)
        scored = tgt != IGNORE_INDEX
        logits, tgt = logits[scored], tgt[scored]

        loss_sum += F.cross_entropy(logits, tgt, reduction="sum").item()
        n_scored += len(tgt)

        correct.append((logits.argmax(-1) == tgt).cpu().numpy())
        value_pred = logits[:, VALUE_MIN:VALUE_MAX + 1].argmax(-1) + VALUE_MIN
        value_correct.append((value_pred == tgt).cpu().numpy())
        bands_seen.append(band_id[start:start + batch_size][scored.cpu().numpy()])

    correct, value_correct = np.concatenate(correct), np.concatenate(value_correct)
    bands_seen = np.concatenate(bands_seen)

    # one entry per lag band that has queries in this batch
    per_band = {}
    for b in np.unique(bands_seen):
        mask = bands_seen == b
        lo, hi = bands[b]
        per_band[int(b)] = {
            "lag_lo": int(lo),
            "lag_hi": int(hi),
            "acc": float(correct[mask].mean()),
            "value_acc": float(value_correct[mask].mean()),
            "n_queries": int(mask.sum()),
        }

    if was_training:
        model.train()

    return {
        "loss": loss_sum / n_scored,
        "acc": float(np.mean([v["acc"] for v in per_band.values()])),
        "value_acc": float(np.mean([v["value_acc"] for v in per_band.values()])),
        "per_band": per_band,
    }


def pinned_hash(condition_id: int, n_pairs: int, n: int) -> str | None:
    """Pinned SHA-256 for (condition, N, test size), or None if that test set is not pinned."""
    pinned = json.loads(HASH_FILE.read_text())
    if n != pinned["n_test"]:
        return None
    key = f"{condition_id}:{condition_name(condition_id)}"
    return pinned["hashes"].get(key, {}).get(str(n_pairs))


def checked_test_set(task: TaskConfig, condition_id: int, n: int,
                     require_pinned: bool = False) -> tuple[dict, str, bool]:
    """The fixed test set, after checking its hash against the pinned one.

    Raises if the regenerated test set differs from the pinned hash, or if require_pinned and
    no hash is pinned for this (condition, N, n). Returns (batch, sha256, pinned).
    """
    batch, sha = make_test_set(task, condition_id, n)
    expected = pinned_hash(condition_id, task.n_pairs, n)
    if expected is not None and sha != expected:
        raise RuntimeError(f"test set for condition {condition_id} (N={task.n_pairs}, n={n}) has "
                           f"hash {sha}, pinned {expected}: the generator or registry changed")
    if expected is None and require_pinned:
        raise RuntimeError(f"no pinned test-set hash for condition {condition_id} "
                           f"(N={task.n_pairs}, n={n}); see scripts/make_test_set_hashes.py")
    return batch, sha, expected is not None


def evaluate_test(model, task: TaskConfig, condition_id: int, n: int, batch_size: int, device,
                  require_pinned: bool = False) -> tuple[dict, dict]:
    """Per-band accuracy on the fixed, hash-checked test set (checked_test_set).
    Returns (result, test batch)."""
    batch, sha, pinned = checked_test_set(task, condition_id, n, require_pinned)
    result = evaluate(model, batch, task.bands, batch_size, device)
    result.update(test_set_sha256=sha, test_set_pinned=pinned)
    return result, batch
