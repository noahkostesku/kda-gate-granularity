"""
Scoring a model on the recall task.

Accuracy is measured only at query positions, per lag band and as the plain average over the
bands present (macro accuracy). The test set is regenerated from its seed and its SHA-256 is
checked against a pinned hash, so every run is scored on exactly the same data.
"""

import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from conditions import condition_name
from tasks import IGNORE_INDEX, VALUE_MAX, VALUE_MIN, TaskConfig, make_test_set

# the pinned test-set hashes, the same file the tests check, so there is only one copy
HASH_FILE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "test_set_hashes.json"


@torch.no_grad()
def evaluate(model, batch: dict, bands: list, batch_size: int, device) -> dict:
    """Loss, accuracy and value-only accuracy at the query positions, per band and macro"""

    was_training = model.training
    model.eval()
    tokens, targets, band_id = batch["tokens"], batch["targets"], batch["band_id"]
    correct, value_correct, bands_seen = [], [], []
    loss_sum, n_scored = 0.0, 0

    for start in range(0, len(tokens), batch_size):
        tok = torch.as_tensor(tokens[start:start + batch_size]).to(device)
        tgt = torch.as_tensor(targets[start:start + batch_size]).to(device)
        logits = model(tok).float()

        # keep the query positions only, every other position has target IGNORE_INDEX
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
    """Pinned SHA-256 for this condition, load and test size, or None if not pinned"""

    pinned = json.loads(HASH_FILE.read_text())
    if n != pinned["n_test"]:
        return None
    key = f"{condition_id}:{condition_name(condition_id)}"
    return pinned["hashes"].get(key, {}).get(str(n_pairs))


def checked_test_set(task: TaskConfig, condition_id: int, n: int, require_pinned: bool = False) -> tuple[dict, str, bool]:
    """The fixed test set, its SHA-256 and whether it was pinned, raising if the hash differs"""

    batch, sha = make_test_set(task, condition_id, n)
    expected = pinned_hash(condition_id, task.n_pairs, n)
    if expected is not None and sha != expected:
        raise RuntimeError(f"test set hash mismatch for condition {condition_id}, N={task.n_pairs}: got {sha}, pinned {expected}")
    if expected is None and require_pinned:
        raise RuntimeError(f"no pinned test-set hash for condition {condition_id}, N={task.n_pairs}")
    return batch, sha, expected is not None


def evaluate_test(model, task: TaskConfig, condition_id: int, n: int, batch_size: int, device, require_pinned: bool = False) -> tuple[dict, dict]:
    """Per-band accuracy on the hash-checked test set, plus the test batch itself"""

    batch, sha, pinned = checked_test_set(task, condition_id, n, require_pinned)
    result = evaluate(model, batch, task.bands, batch_size, device)
    result.update(test_set_sha256=sha, test_set_pinned=pinned)
    return result, batch
