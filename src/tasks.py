"""The multi-timescale recall (MTR) task: synthetic sequences that test memory at several
distances at once.

A sequence is mostly random filler tokens. Hidden in it are N key-value pairs. Each pair appears
twice: first it is written (the key token, then its value token), and some tokens later the key
appears again (the query) and the model must predict the value that follows. Only that prediction
is scored. The distance between the write and the query is the pair's lag.

Lags come from 8 lag bands, b0 (16-22 tokens) to b7 (724-1024 tokens), each about 1.7x longer
than the one before. A condition uses m of the bands. With mixture "within", every sequence holds
pairs from all m bands, so the model needs several memory timescales at the same time. With
"between", each sequence uses one band only. With key_cue, the key token tells the model which
band a pair belongs to (each band has its own block of keys).

make_batch builds training and validation batches from a random generator the caller passes in.
make_test_set builds the fixed test set of a condition (src/conditions.py), whose hash is pinned.
"""
import hashlib
from dataclasses import dataclass, field

import numpy as np

# Vocabulary layout: token ids 0..1312, in four ranges. The generator never emits PAD_TOKEN:
# every sequence has the same length, so nothing is padded.
PAD_TOKEN = 0
FILLER_MIN, FILLER_MAX = 1, 32
KEY_MIN, KEY_MAX = 33, 1056
VALUE_MIN, VALUE_MAX = 1057, 1312
VOCAB_SIZE = 1313
IGNORE_INDEX = -100  # targets at unscored positions (cross-entropy ignore_index)
TEST_SEED_OFFSET = 2_000_000  # test set of condition c: rng(TEST_SEED_OFFSET + c)

# key_cue: band b (index into cfg.bands) uses keys KEY_MIN + 128b .. KEY_MIN + 128b + 127, so a
# key's block tells the model which band (how long a lag) to expect
KEY_BLOCK = 128
N_KEY_BLOCKS = (KEY_MAX - KEY_MIN + 1) // KEY_BLOCK  # 8

# Placement. A pair needs 4 free positions (key and value at the write, key and value at the
# query). Up to 1,000 random write positions are tried per lag; if none is free, a new lag is
# drawn from the same band, at most MAX_LAG_RESAMPLES times, and then the generator gives up.
MAX_TRIES_PER_LAG = 1000
TRY_CHUNK = 16
MAX_LAG_RESAMPLES = 100

# The 8 lag bands as (shortest lag, longest lag), in tokens.
DEFAULT_BANDS: list[tuple[int, int]] = [
    (16, 22),     # b0
    (28, 39),     # b1
    (48, 67),     # b2
    (82, 116),    # b3
    (141, 200),   # b4
    (244, 344),   # b5
    (420, 594),   # b6
    (724, 1024),  # b7
]


@dataclass
class TaskConfig:
    """One MTR condition. band_ids index into bands; n_pairs is the total load N per sequence,
    split equally over the bands (within) or all from one band per sequence (between). The
    defaults are the generator's, not the study's: configs/base.yaml sets N = 128 (DEV-11).
    """

    seq_len: int = 1280
    bands: list[tuple[int, int]] = field(default_factory=lambda: list(DEFAULT_BANDS))
    band_ids: list[int] = field(default_factory=lambda: [0, 2, 5, 7])
    n_pairs: int = 32
    mixture: str = "within"
    key_cue: bool = True


def _check_config(cfg: TaskConfig):
    """Raise ValueError if the config cannot be generated (bad mixture, lags that do not fit in
    the sequence, more pairs than keys, ...)."""
    N, m = cfg.n_pairs, len(cfg.band_ids)
    if cfg.mixture not in ("within", "between"):
        raise ValueError("mixture must be 'within' or 'between'")
    if cfg.mixture == "within" and N % m != 0:
        raise ValueError("n_pairs must be divisible by number of bands")
    for bid in cfg.band_ids:
        lo, hi = cfg.bands[bid]
        if not 1 <= lo <= hi:
            raise ValueError(f"bad band {bid}: {(lo, hi)}")
        if hi > cfg.seq_len - 2:
            raise ValueError(f"band {bid} max lag {hi} does not fit in seq_len {cfg.seq_len}")
    if cfg.key_cue:
        if len(cfg.bands) > N_KEY_BLOCKS:
            raise ValueError(f"key_cue supports at most {N_KEY_BLOCKS} bands")
        per_band = N if cfg.mixture == "between" else N // m
        if per_band > KEY_BLOCK:
            raise ValueError(f"{per_band} pairs per band exceeds the {KEY_BLOCK}-key block")
    elif N > KEY_MAX - KEY_MIN + 1:
        raise ValueError("n_pairs exceeds the number of key tokens")


def _sample_lags(rng, lo, hi):
    """Integer lags in [lo, hi], drawn log-uniformly (short lags in a band are as likely per
    octave as long ones), then rounded."""
    sampled = np.exp(rng.uniform(np.log(lo), np.log(hi)))
    return np.clip(np.rint(sampled), lo, hi).astype(np.int64)


def _sample_keys(cfg, pair_bands, rng):
    """Key tokens [B, N], unique within each sequence.

    Without key_cue, keys are drawn from the whole key range. With key_cue, each pair's key comes
    from its band's block of 128 keys.
    """
    B, N = pair_bands.shape
    if not cfg.key_cue:
        perm = rng.permuted(np.tile(np.arange(KEY_MAX - KEY_MIN + 1), (B, 1)), axis=1)
        return KEY_MIN + perm[:, :N]

    n_bands = len(cfg.bands)
    perm = rng.permuted(np.tile(np.arange(KEY_BLOCK), (B, n_bands, 1)), axis=2)

    # occurrence index of each pair among same-band pairs in its sequence
    onehot = pair_bands[:, :, None] == np.arange(n_bands)
    occ = np.take_along_axis(np.cumsum(onehot, axis=1) - 1, pair_bands[:, :, None], axis=2)[:, :, 0]

    rows = np.arange(B)[:, None]
    return KEY_MIN + KEY_BLOCK * pair_bands + perm[rows, pair_bands, occ]


def _retry_placement(rng, occupied, current_lag, T):
    """Find a free write position for a pair with lag current_lag in a sequence of length T.

    Tries up to MAX_TRIES_PER_LAG uniformly random positions (the first try was already made by
    the caller) and returns the first one whose 4 slots are free, or None if all are taken.
    """
    occ = np.frombuffer(occupied, dtype=np.uint8).astype(bool)
    max_p = T - current_lag - 2
    for start in range(1, MAX_TRIES_PER_LAG, TRY_CHUNK):
        cand = rng.integers(0, max_p + 1, size=min(TRY_CHUNK, MAX_TRIES_PER_LAG - start))
        q = cand + current_lag
        free = ~(occ[cand] | occ[cand + 1] | occ[q] | occ[q + 1])
        if free.any():
            return int(cand[np.argmax(free)])
    return None


def make_batch(cfg: TaskConfig, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Generate B sequences of the task. All randomness comes from rng.

    Returns
         tokens  int64 [B, T]  model input
         targets int64 [B, T]  value token at scored positions, -100 elsewhere
         band_id int64 [B, T]  band index at scored positions, -1 elsewhere
         lag     int64 [B, T]  lag at scored positions, -1 elsewhere
    A scored position is a query: the second appearance of a key. The target there is the pair's
    value, which is also the next input token.
    """
    _check_config(cfg)
    B = batch_size
    T = cfg.seq_len
    N = cfg.n_pairs

    # start from random filler everywhere; pairs are written over it below
    tokens = rng.integers(FILLER_MIN, FILLER_MAX + 1, size=(B, T), dtype=np.int64)
    targets = np.full((B, T), IGNORE_INDEX, dtype=np.int64)
    band_id = np.full((B, T), -1, dtype=np.int64)
    lag = np.full((B, T), -1, dtype=np.int64)

    # band of every pair: within = N/m from each band, between = all N from one band per sequence
    band_ids = np.asarray(cfg.band_ids, dtype=np.int64)
    if cfg.mixture == "within":
        pair_bands = np.tile(np.repeat(band_ids, N // len(band_ids)), (B, 1))
    else:
        pair_bands = np.repeat(rng.choice(band_ids, size=B)[:, None], N, axis=1)

    bands = np.asarray(cfg.bands, dtype=np.int64)
    lo, hi = bands[pair_bands, 0], bands[pair_bands, 1]

    # sample all lags, keys and values up front
    lags = _sample_lags(rng, lo, hi)
    keys = _sample_keys(cfg, pair_bands, rng)
    values = rng.integers(VALUE_MIN, VALUE_MAX + 1, size=(B, N), dtype=np.int64)

    # first try for every pair drawn up front (uniform on [0, T - L - 2]); retries drawn as needed
    first_try = np.floor(rng.random((B, N)) * (T - lags - 1)).astype(np.int64)
    order = np.argsort(-lags, axis=1, kind="stable")  # longest lags first
    write_pos = np.empty((B, N), dtype=np.int64)
    final_lag = lags.copy()

    # place the pairs of each sequence one by one, marking the positions they take
    for b in range(B):
        occupied = bytearray(T)

        for i in order[b].tolist():
            current_lag = int(lags[b, i])
            p = int(first_try[b, i])

            q = p + current_lag
            if occupied[p] or occupied[p + 1] or occupied[q] or occupied[q + 1]:
                p = _retry_placement(rng, occupied, current_lag, T)
                n_resamples = 0
                while p is None:
                    # every try failed: resample the lag from the same band
                    n_resamples += 1
                    if n_resamples > MAX_LAG_RESAMPLES:
                        raise RuntimeError(
                            f"could not place pair {i} of sequence {b} "
                            f"(n_pairs={N} too large for seq_len={T}?)")
                    current_lag = int(_sample_lags(rng, lo[b, i], hi[b, i]))
                    p = _retry_placement(rng, occupied, current_lag, T)

            q = p + current_lag
            occupied[p] = occupied[p + 1] = occupied[q] = occupied[q + 1] = 1
            write_pos[b, i] = p
            final_lag[b, i] = current_lag

    # write every pair into the sequence: key, value at the write; key, value again at the query
    rows = np.arange(B)[:, None]
    query_pos = write_pos + final_lag
    tokens[rows, write_pos] = keys
    tokens[rows, write_pos + 1] = values
    tokens[rows, query_pos] = keys
    tokens[rows, query_pos + 1] = values
    targets[rows, query_pos] = values
    band_id[rows, query_pos] = pair_bands
    lag[rows, query_pos] = final_lag

    return {"tokens": tokens, "targets": targets, "band_id": band_id, "lag": lag}


def make_test_set(cfg: TaskConfig, condition_id: int, n: int = 2000) -> tuple[dict, str]:
    """The fixed test set of a condition: n sequences from rng(TEST_SEED_OFFSET + condition_id).

    Returns (batch, sha256 hex of tokens.tobytes() + targets.tobytes()). The hash is what
    tests/fixtures/test_set_hashes.json pins.
    """
    batch = make_batch(cfg, n, np.random.default_rng(TEST_SEED_OFFSET + condition_id))
    digest = hashlib.sha256(batch["tokens"].tobytes() + batch["targets"].tobytes()).hexdigest()
    return batch, digest
