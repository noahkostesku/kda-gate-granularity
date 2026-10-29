import numpy as np
import time
from tasks import TaskConfig, make_batch, make_test_set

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
    """
    Each sequence should contain N unique keys.

    Each key appears exactly twice:
    once at the write and once at the query.
    """
    cfg = get_config()
    rng = np.random.default_rng(2)

    batch = make_batch(cfg, 4, rng)

    for b in range(4):
        tokens = batch['tokens'][b]

        # key token range is 33 through 1056
        keys = tokens[(tokens>=33) & (tokens <= 1056)]
        unique_keys, counts = np.unique(keys, return_counts=True)

        #there should be exactly N distinct keys
        assert len(unique_keys) == cfg.n_pairs

        # every key should occur exactly twice
        assert np.all(counts == 2)

def test_within_has_equal_counts_per_band():
    """
    In the within condition, every selected band should contribute
    an equal number of pairs to each sequence.
    """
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
    """
    In the between condition, all N pairs in one sequence
    must come from the same band.
    """
    cfg = get_config(mixture="between")
    rng = np.random.default_rng(4)

    batch = make_batch(cfg, batch_size=8, rng=rng)

    for b in range(8):
        scored = batch["targets"][b] != -100
        bands = batch["band_id"][b][scored]

        unique_bands = np.unique(bands)

        # Exactly one band should occur in this sequence.
        assert len(unique_bands) == 1

        # That band must be one of the requested bands.
        assert unique_bands[0] in cfg.band_ids

        # All N pairs should be present.
        assert len(bands) == cfg.n_pairs


def test_scored_target_matches_written_value():
    """
    At every query position:

        query_position - lag = original write position

    The query key must match the original key,
    and the target must equal the value written with that key.
    """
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

            # Same key at write and query.
            assert write_key == query_key

            # Target must be the value stored with the key.
            assert target == write_value

            # Query occurrence should also contain the same value.
            assert query_value == write_value


def test_same_seed_produces_identical_batch():
    """Two generators with the same seed must produce identical batches."""
    cfg = get_config()

    rng1 = np.random.default_rng(12345)
    rng2 = np.random.default_rng(12345)

    batch1 = make_batch(
        cfg,
        batch_size=4,
        rng=rng1,
    )

    batch2 = make_batch(
        cfg,
        batch_size=4,
        rng=rng2,
    )

    for name in [
        "tokens",
        "targets",
        "band_id",
        "lag",
    ]:
        assert np.array_equal(
            batch1[name],
            batch2[name],
        )

def test_different_seed_changes_batch():
    """
    Different random seeds should normally produce different data.

    This is not explicitly required by the guide, but it is a useful
    sanity check that the supplied RNG is actually being used.
    """
    cfg = get_config()

    rng1 = np.random.default_rng(100)
    rng2 = np.random.default_rng(101)

    batch1 = make_batch(
        cfg,
        batch_size=2,
        rng=rng1,
    )

    batch2 = make_batch(
        cfg,
        batch_size=2,
        rng=rng2,
    )

    assert not np.array_equal(
        batch1["tokens"],
        batch2["tokens"],
    )


def test_output_shapes():
    """All four returned arrays should have shape [B, T]."""
    cfg = get_config()
    rng = np.random.default_rng(6)

    batch = make_batch(
        cfg,
        batch_size=5,
        rng=rng,
    )

    expected_shape = (
        5,
        cfg.seq_len,
    )

    assert batch["tokens"].shape == expected_shape
    assert batch["targets"].shape == expected_shape
    assert batch["band_id"].shape == expected_shape
    assert batch["lag"].shape == expected_shape


def test_output_dtypes():
    """The specification requires int64 arrays."""
    cfg = get_config()
    rng = np.random.default_rng(7)

    batch = make_batch(
        cfg,
        batch_size=2,
        rng=rng,
    )

    assert batch["tokens"].dtype == np.int64
    assert batch["targets"].dtype == np.int64
    assert batch["band_id"].dtype == np.int64
    assert batch["lag"].dtype == np.int64


def test_unscored_positions_have_sentinel_values():
    """
    Unscored positions should use:
        targets = -100
        band_id = -1
        lag = -1
    """
    cfg = get_config()
    rng = np.random.default_rng(8)

    batch = make_batch(
        cfg,
        batch_size=4,
        rng=rng,
    )

    for b in range(4):
        unscored = batch["targets"][b] == -100

        assert np.all(
            batch["band_id"][b][unscored] == -1
        )

        assert np.all(
            batch["lag"][b][unscored] == -1
        )


def test_token_ranges():
    """
    All generated tokens should belong to one of the valid token ranges:

        filler: 1-32
        key:    33-1056
        value:  1057-1312

    PAD=0 should not normally occur for T=1280.
    """
    cfg = get_config()
    rng = np.random.default_rng(9)

    batch = make_batch(
        cfg,
        batch_size=4,
        rng=rng,
    )

    tokens = batch["tokens"]

    assert np.all(tokens >= 1)
    assert np.all(tokens <= 1312)


def test_test_set_hash_is_stable():
    """
    The same condition_id and configuration should produce
    the exact same fixed test set and SHA256 hash.
    """
    cfg = get_config()

    # Use a small n here so the unit test stays fast.
    batch1, hash1 = make_test_set(
        cfg,
        condition_id=0,
        n=20,
    )

    batch2, hash2 = make_test_set(
        cfg,
        condition_id=0,
        n=20,
    )

    assert hash1 == hash2

    assert np.array_equal(
        batch1["tokens"],
        batch2["tokens"],
    )

    assert np.array_equal(
        batch1["targets"],
        batch2["targets"],
    )


def test_different_condition_ids_produce_different_test_sets():
    """
    Different condition IDs use different fixed seeds and should
    therefore create different test sets/hashes.
    """
    cfg = get_config()

    _, hash1 = make_test_set(
        cfg,
        condition_id=0,
        n=20,
    )

    _, hash2 = make_test_set(
        cfg,
        condition_id=1,
        n=20,
    )

    assert hash1 != hash2

def test_time():

    cfg = TaskConfig(
        seq_len=1280,
        band_ids=[0, 2, 5, 7],
        n_pairs=32,
        mixture="within",
    )

    rng = np.random.default_rng(0)

    start = time.perf_counter()

    batch = make_batch(
        cfg,
        batch_size=64,
        rng=rng,
    )

    end = time.perf_counter()

    print("Time:", end - start)