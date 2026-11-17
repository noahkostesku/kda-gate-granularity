"""
The recall task, every condition is built as the paper describes, the data is reproducible and the test sets match their pinned hashes
"""

import json
from pathlib import Path
import numpy as np
import pytest
from conditions import CONDITIONS, condition_config
from tasks import TaskConfig, make_batch, make_test_set

FIXTURES = Path(__file__).parent / "fixtures"

@pytest.mark.parametrize("cid", [0, 1, 2, 3, 4, 5, 6, 7])
def test_every_condition_has_N_pairs_split_by_band(cid):
    """Each sequence holds exactly N pairs, split equally over the bands (or all from one band between sequences), each lag inside its band"""

    cfg = condition_config(cid, n_pairs=32)
    batch = make_batch(cfg, 8, np.random.default_rng(15))
    for b in range(8):
        scored = batch["targets"][b] != -100  # -100 marks an unscored position
        bands = batch["band_id"][b][scored]
        assert scored.sum() == 32
        if cfg.mixture == "within":
            for band in cfg.band_ids:
                assert np.sum(bands == band) == 32 // len(cfg.band_ids)
        else:
            assert len(np.unique(bands)) == 1
        for band, lag in zip(bands, batch["lag"][b][scored]):
            lo, hi = cfg.bands[band]
            assert lo <= lag <= hi


def test_query_recalls_the_written_value():
    """At every query, lag tokens back is the same key, and the target is the value written after it"""

    cfg = TaskConfig(seq_len=1280, band_ids=[0, 2, 5, 7], n_pairs=32)
    batch = make_batch(cfg, 4, np.random.default_rng(5))
    for b in range(4):
        for q in np.where(batch["targets"][b] != -100)[0]:
            write = q - batch["lag"][b, q]
            assert batch["tokens"][b, write] == batch["tokens"][b, q]  # same key at write and query
            assert batch["targets"][b, q] == batch["tokens"][b, write + 1]  # target is the written value


@pytest.mark.parametrize("key_cue", [True, False])
@pytest.mark.parametrize("mixture", ["within", "between"])
def test_keys_unique(key_cue, mixture):
    """No key appears in two pairs of the same sequence"""

    cfg = TaskConfig(band_ids=[0, 2, 5, 7], n_pairs=64, mixture=mixture, key_cue=key_cue)
    batch = make_batch(cfg, 20, np.random.default_rng(14))
    for b in range(20):
        keys = batch["tokens"][b][batch["targets"][b] != -100]
        assert len(np.unique(keys)) == cfg.n_pairs


@pytest.mark.parametrize("mixture", ["within", "between"])
def test_key_cue_keys_lie_in_band_block(mixture):
    """With key cues on, every key of band b comes from that band's own block of 128 keys"""

    cfg = TaskConfig(band_ids=list(range(8)) if mixture == "within" else [0, 2, 5, 7], n_pairs=64, mixture=mixture, key_cue=True)
    batch = make_batch(cfg, 50, np.random.default_rng(11))
    scored = batch["targets"] != -100
    keys, bands = batch["tokens"][scored], batch["band_id"][scored]
    assert np.all((keys >= 33 + 128 * bands) & (keys <= 160 + 128 * bands))


def test_same_seed_same_batch():
    """The same seed gives the same training batch"""

    cfg = TaskConfig(seq_len=1280, band_ids=[0, 2, 5, 7], n_pairs=32)
    a = make_batch(cfg, 4, np.random.default_rng(12345))
    b = make_batch(cfg, 4, np.random.default_rng(12345))
    for name in ["tokens", "targets", "band_id", "lag"]:
        assert np.array_equal(a[name], b[name])


def test_test_set_hashes_match_pinned():
    """Every registered test set still has the SHA-256 pinned in fixtures/test_set_hashes.json"""
    
    pinned = json.loads((FIXTURES / "test_set_hashes.json").read_text())
    assert set(pinned["hashes"]) == {f"{cid}:{c[0]}" for cid, c in CONDITIONS.items()}  # every condition is pinned
    for key, by_n in pinned["hashes"].items():
        cid = int(key.split(":")[0])
        for n_pairs, expected in by_n.items():
            _, digest = make_test_set(condition_config(cid, int(n_pairs)), cid, pinned["n_test"])
            assert digest == expected, f"test set {key} N={n_pairs} changed"
