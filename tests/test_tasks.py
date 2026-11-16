"""src/tasks.py and src/conditions.py: the MTR generator (lags in band, unique keys, key_cue blocks,
equal pairs per band, fixed N), determinism, and the pinned test-set hashes."""
import json
from pathlib import Path

import numpy as np
import pytest

from conditions import CONDITIONS, condition_config, condition_id_for
from tasks import TaskConfig, make_batch, make_test_set

FIXTURES = Path(__file__).parent / "fixtures"

def get_config(mixture="within"):
    return TaskConfig(seq_len=1280, band_ids=[0,2,5,7], n_pairs=32, mixture=mixture)

def test_exact_number_of_scored_positions():
    """Each sequence should contain exactly N query/scored positions."""
    cfg = get_config()
    rng = np.random.default_rng(0)
    batch = make_batch(cfg, batch_size=4, rng=rng)
    for b in range(4):
        scored = batch['targets'][b] != -100
        assert scored.sum() == cfg.n_pairs

def test_lags_are_inside_correct_band():
    """Every recorded lag must fall inside its recorded band's range."""
    cfg = get_config()
    rng = np.random.default_rng(1)
    batch = make_batch(cfg, 4, rng)
    for b in range(4):
        scored_positions = np.where(batch['targets'][b] != -100)[0]
        for pos in scored_positions:
            band = batch['band_id'][b, pos]
            lag = batch['lag'][b,pos]
            lo, hi = cfg.bands[band]
            assert lo <= lag <= hi


def test_keys_unique_within_sequence():
    """Each sequence holds N unique keys, each appearing twice: at the write and at the query."""
    cfg = get_config()
    rng = np.random.default_rng(2)
    batch = make_batch(cfg, 4, rng)
    for b in range(4):
        tokens = batch['tokens'][b]
        keys = tokens[(tokens>=33) & (tokens <= 1056)]
        unique_keys, counts = np.unique(keys, return_counts=True)
        assert len(unique_keys) == cfg.n_pairs
        assert np.all(counts == 2)

def test_within_has_equal_counts_per_band():
    """Within: every selected band contributes the same number of pairs to each sequence."""
    cfg = get_config()
    rng = np.random.default_rng(3)
    batch = make_batch(cfg, 4, rng)
    expected_count = (cfg.n_pairs // len(cfg.band_ids))
    for b in range(4):
        scored = batch['targets'][b] != -100
        bands = batch['band_id'][b][scored]
        for band in cfg.band_ids:
            actual_count = np.sum(bands == band)
            assert actual_count == expected_count

def test_between_uses_one_band_per_sequence():
    """Between: all N pairs of a sequence come from one band."""
    cfg = get_config(mixture="between")
    rng = np.random.default_rng(4)
    batch = make_batch(cfg, batch_size=8, rng=rng)
    for b in range(8):
        scored = batch["targets"][b] != -100
        bands = batch["band_id"][b][scored]
        unique_bands = np.unique(bands)
        assert len(unique_bands) == 1
        assert unique_bands[0] in cfg.band_ids
        assert len(bands) == cfg.n_pairs


def test_scored_target_matches_written_value():
    """At every query, lag tokens back is the write: same key, and the target is its value."""
    cfg = get_config()
    rng = np.random.default_rng(5)
    batch = make_batch(cfg, batch_size=4, rng=rng)
    for b in range(4):
        scored_positions = np.where(batch["targets"][b] != -100)[0]
        for query_pos in scored_positions:
            current_lag = batch["lag"][b, query_pos]
            write_pos = query_pos - current_lag
            write_key = batch["tokens"][b, write_pos]
            write_value = batch["tokens"][b, write_pos + 1]
            query_key = batch["tokens"][b, query_pos]
            query_value = batch["tokens"][b, query_pos + 1]
            target = batch["targets"][b, query_pos]
            assert write_key == query_key
            assert target == write_value
            assert query_value == write_value


def test_same_seed_produces_identical_batch():
    """Two generators with the same seed must produce identical batches."""
    cfg = get_config()
    rng1 = np.random.default_rng(12345)
    rng2 = np.random.default_rng(12345)
    batch1 = make_batch(cfg, batch_size=4, rng=rng1)
    batch2 = make_batch(cfg, batch_size=4, rng=rng2)
    for name in ["tokens", "targets", "band_id", "lag"]:
        assert np.array_equal(batch1[name], batch2[name])

def test_different_seed_changes_batch():
    """Different seeds give different data, so the supplied rng is the one in use."""
    cfg = get_config()
    rng1 = np.random.default_rng(100)
    rng2 = np.random.default_rng(101)
    batch1 = make_batch(cfg, batch_size=2, rng=rng1)
    batch2 = make_batch(cfg, batch_size=2, rng=rng2)
    assert not np.array_equal(batch1["tokens"], batch2["tokens"])


def test_output_shapes():
    """All four returned arrays should have shape [B, T]."""
    cfg = get_config()
    rng = np.random.default_rng(6)
    batch = make_batch(cfg, batch_size=5, rng=rng)
    expected_shape = (5, cfg.seq_len)
    assert batch["tokens"].shape == expected_shape
    assert batch["targets"].shape == expected_shape
    assert batch["band_id"].shape == expected_shape
    assert batch["lag"].shape == expected_shape


def test_output_dtypes():
    """All four arrays are int64 (the test-set hash is taken over the bytes of two of them)."""
    cfg = get_config()
    rng = np.random.default_rng(7)
    batch = make_batch(cfg, batch_size=2, rng=rng)
    assert batch["tokens"].dtype == np.int64
    assert batch["targets"].dtype == np.int64
    assert batch["band_id"].dtype == np.int64
    assert batch["lag"].dtype == np.int64


def test_unscored_positions_have_sentinel_values():
    """Unscored positions have targets = -100, band_id = -1 and lag = -1."""
    cfg = get_config()
    rng = np.random.default_rng(8)
    batch = make_batch(cfg, batch_size=4, rng=rng)
    for b in range(4):
        unscored = batch["targets"][b] == -100
        assert np.all(batch["band_id"][b][unscored] == -1)
        assert np.all(batch["lag"][b][unscored] == -1)


def test_token_ranges():
    """Every token is a filler (1-32), a key (33-1056) or a value (1057-1312); PAD = 0 never
    occurs."""
    cfg = get_config()
    rng = np.random.default_rng(9)
    batch = make_batch(cfg, batch_size=4, rng=rng)
    tokens = batch["tokens"]
    assert np.all(tokens >= 1)
    assert np.all(tokens <= 1312)


def test_test_set_hash_is_stable():
    """The same condition and config give the same test set and SHA-256, call after call."""
    cfg = get_config()
    # Use a small n here so the unit test stays fast.
    batch1, hash1 = make_test_set(cfg, condition_id=0, n=20)
    batch2, hash2 = make_test_set(cfg, condition_id=0, n=20)
    assert hash1 == hash2
    assert np.array_equal(batch1["tokens"], batch2["tokens"])
    assert np.array_equal(batch1["targets"], batch2["targets"])


def test_different_condition_ids_produce_different_test_sets():
    """Different condition IDs use different seeds, so their test sets and hashes differ."""
    cfg = get_config()
    _, hash1 = make_test_set(cfg, condition_id=0, n=20)
    _, hash2 = make_test_set(cfg, condition_id=1, n=20)
    assert hash1 != hash2


def test_full_key_and_value_ranges_are_reachable():
    """Uncued keys reach both ends of 33-1056 and values both ends of 1057-1312."""
    cfg = TaskConfig(band_ids=list(range(8)), n_pairs=64, key_cue=False)
    batch = make_batch(cfg, 500, np.random.default_rng(10))
    tokens = batch["tokens"]
    keys = tokens[(tokens >= 33) & (tokens <= 1056)]
    values = batch["targets"][batch["targets"] != -100]
    assert keys.min() == 33 and keys.max() == 1056
    assert values.min() == 1057 and values.max() == 1312


@pytest.mark.parametrize("mixture", ["within", "between"])
def test_key_cue_keys_lie_in_band_block(mixture):
    """key_cue=True: every scored key lies in 33+128b .. 160+128b for its band b."""
    cfg = TaskConfig(band_ids=list(range(8)) if mixture == "within" else [0, 2, 5, 7],
                     n_pairs=64, mixture=mixture, key_cue=True)
    batch = make_batch(cfg, 50, np.random.default_rng(11))
    scored = batch["targets"] != -100
    keys = batch["tokens"][scored]
    bands = batch["band_id"][scored]
    assert np.all(keys >= 33 + 128 * bands)
    assert np.all(keys <= 160 + 128 * bands)


def test_key_cue_uses_band_index_in_cfg_bands():
    """The smoke config's own two bands use blocks 0 and 1."""
    cfg = condition_config(8, n_pairs=8)
    batch = make_batch(cfg, 50, np.random.default_rng(12))
    scored = batch["targets"] != -100
    keys = batch["tokens"][scored]
    bands = batch["band_id"][scored]
    assert set(np.unique(bands)) == {0, 1}
    assert np.all((keys >= 33 + 128 * bands) & (keys <= 160 + 128 * bands))


def test_uncued_keys_span_full_range():
    """key_cue=False: keys are not tied to their band's block."""
    cfg = TaskConfig(band_ids=[0, 2, 5, 7], n_pairs=32, key_cue=False)
    batch = make_batch(cfg, 50, np.random.default_rng(13))
    scored = batch["targets"] != -100
    keys = batch["tokens"][scored]
    bands = batch["band_id"][scored]
    in_block = (keys >= 33 + 128 * bands) & (keys <= 160 + 128 * bands)
    assert in_block.mean() < 0.5
    assert keys.min() < 33 + 128 and keys.max() > 1056 - 128


@pytest.mark.parametrize("key_cue", [True, False])
@pytest.mark.parametrize("mixture", ["within", "between"])
def test_keys_unique_in_both_modes(key_cue, mixture):
    cfg = TaskConfig(band_ids=[0, 2, 5, 7], n_pairs=64, mixture=mixture, key_cue=key_cue)
    batch = make_batch(cfg, 20, np.random.default_rng(14))
    for b in range(20):
        scored = batch["targets"][b] != -100
        keys = batch["tokens"][b][scored]
        assert len(np.unique(keys)) == cfg.n_pairs


@pytest.mark.parametrize("cid", [0, 1, 2, 3, 4, 5, 6, 7])
def test_total_n_fixed_across_conditions(cid):
    """Every registered condition has exactly N pairs per sequence, split equally (within)."""
    cfg = condition_config(cid, n_pairs=32)
    batch = make_batch(cfg, 8, np.random.default_rng(15))
    for b in range(8):
        scored = batch["targets"][b] != -100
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


def test_infeasible_load_raises():
    """A sequence that cannot be built raises instead of looping forever."""
    cfg = TaskConfig(band_ids=[7], n_pairs=320, key_cue=False)
    with pytest.raises(RuntimeError):
        make_batch(cfg, 1, np.random.default_rng(16))


def test_lag_longer_than_sequence_raises():
    cfg = TaskConfig(seq_len=500, band_ids=[7])
    with pytest.raises(ValueError):
        make_batch(cfg, 1, np.random.default_rng(17))


def test_condition_registry_is_consistent():
    """IDs map to unique names and configs; base config resolves to mtr_m4."""
    names = [c[0] for c in CONDITIONS.values()]
    assert len(names) == len(set(names))
    for cid in CONDITIONS:
        assert condition_id_for(condition_config(cid, n_pairs=8)) == cid
    assert condition_id_for(TaskConfig()) == 2


def test_test_set_uses_condition_seed():
    """Test set = make_batch with rng seed 2_000_000 + condition_id."""
    cfg = condition_config(2, n_pairs=32)
    batch, _ = make_test_set(cfg, condition_id=2, n=10)
    expected = make_batch(cfg, 10, np.random.default_rng(2_000_002))
    assert np.array_equal(batch["tokens"], expected["tokens"])


def test_test_set_hashes_match_pinned():
    """Every registered test set matches tests/fixtures/test_set_hashes.json.
    A failure here means the generator or registry changed the test sets. That must be
    deliberate: regenerate with scripts/make_test_set_hashes.py and log the deviation.
    """
    pinned = json.loads((FIXTURES / "test_set_hashes.json").read_text())
    assert set(pinned["hashes"]) == {f"{cid}:{c[0]}" for cid, c in CONDITIONS.items()}
    for key, by_n in pinned["hashes"].items():
        cid = int(key.split(":")[0])
        for n_pairs, expected in by_n.items():
            _, digest = make_test_set(condition_config(cid, int(n_pairs)), cid, pinned["n_test"])
            assert digest == expected, f"test set {key} N={n_pairs} changed"


@pytest.mark.parametrize("cid", [0, 4, 5, 2, 6])  # m=1 (b3, b0, b7), m=4, between control
def test_key_cue_placement_at_largest_pilot_load(cid):
    """N=128 (pilot stage-1 fallback): up to the full 128-key block per band, T=1280.
    Keys unique, in their band's block, each written at q-lag with its value next to it, and the
    4 positions of every pair (key, value, query, query+1) disjoint from all other pairs'."""
    cfg = condition_config(cid, n_pairs=128)
    batch = make_batch(cfg, 16, np.random.default_rng(15))
    for b in range(16):
        tokens = batch["tokens"][b]
        q = np.where(batch["targets"][b] != -100)[0]
        bands, lags = batch["band_id"][b, q], batch["lag"][b, q]
        keys, p = tokens[q], q - lags
        assert len(q) == 128 and len(np.unique(keys)) == 128
        assert np.all((keys >= 33 + 128 * bands) & (keys <= 160 + 128 * bands))
        assert all(cfg.bands[bd][0] <= L <= cfg.bands[bd][1] for bd, L in zip(bands, lags))
        assert (np.array_equal(tokens[p], keys)
                and np.array_equal(tokens[p + 1], batch["targets"][b, q]))
        used = np.concatenate([p, p + 1, q, q + 1])
        assert len(np.unique(used)) == 4 * 128 and used.max() < cfg.seq_len
