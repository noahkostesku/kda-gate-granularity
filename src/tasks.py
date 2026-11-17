"""
Multi-timescale recall (MTR) task: synthetic sequences that test memory at several lags at once.

Each sequence is random filler with N key-value pairs hidden in it. A pair is written once and its
key repeats some tokens later (the lag), where the model must predict the value. Lags come from
8 bands, b0 (16-22 tokens) to b7 (724-1024 tokens).
"""

import hashlib
from dataclasses import dataclass, field
import numpy as np

PAD_TOKEN = 0 # never emitted, every sequence has the same length
FILLER_MIN, FILLER_MAX = 1, 32 # random filler tokens
KEY_MIN, KEY_MAX = 33, 1056 # key tokens
VALUE_MIN, VALUE_MAX = 1057, 1312 # value tokens
VOCAB_SIZE = 1313 # vocabulary size (token ids 0..1312)
IGNORE_INDEX = -100  # targets at unscored positions (cross-entropy ignore_index)
TEST_SEED_OFFSET = 2_000_000  # test set of condition c is drawn from rng(TEST_SEED_OFFSET + c)
KEY_BLOCK = 128 # with key_cue, each band draws keys from its own block of 128
N_KEY_BLOCKS = (KEY_MAX - KEY_MIN + 1) // KEY_BLOCK  # 8 blocks, one per band
# placement: a pair needs 4 free positions (key and value at the write and at the query)
MAX_TRIES_PER_LAG = 1000  # random write positions tried per lag before resampling the lag
TRY_CHUNK = 16  # positions tried per attempt
MAX_LAG_RESAMPLES = 100  # lag resamples before the generator gives up

# the 8 lag bands as (shortest, longest) lag in tokens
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
    """One task condition. The study's values come from configs/base.yaml, not these defaults"""

    seq_len: int = 1280
    bands: list[tuple[int, int]] = field(default_factory=lambda: list(DEFAULT_BANDS))
    band_ids: list[int] = field(default_factory=lambda: [0, 2, 5, 7])
    n_pairs: int = 32
    mixture: str = "within"
    key_cue: bool = True


def _check_config(cfg: TaskConfig):
    """Safety. Raise ValueError if the config cannot be generated"""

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
    """Integer lags in [lo, hi], drawn log-uniformly"""

    sampled = np.exp(rng.uniform(np.log(lo), np.log(hi)))
    return np.clip(np.rint(sampled), lo, hi).astype(np.int64)


def _sample_keys(cfg, pair_bands, rng):
    """Key tokens [B, N], unique per sequence, from each band's own block when key_cue is on"""

    B, N = pair_bands.shape
    if not cfg.key_cue:
        perm = rng.permuted(np.tile(np.arange(KEY_MAX - KEY_MIN + 1), (B, 1)), axis=1)
        return KEY_MIN + perm[:, :N]

    n_bands = len(cfg.bands)
    perm = rng.permuted(np.tile(np.arange(KEY_BLOCK), (B, n_bands, 1)), axis=2)

    # position of each pair among the pairs of the same band in its sequence
    onehot = pair_bands[:, :, None] == np.arange(n_bands)
    occ = np.take_along_axis(np.cumsum(onehot, axis=1) - 1, pair_bands[:, :, None], axis=2)[:, :, 0]

    rows = np.arange(B)[:, None]
    return KEY_MIN + KEY_BLOCK * pair_bands + perm[rows, pair_bands, occ]


def _retry_placement(rng, occupied, current_lag, T):
    """A free write position for this lag, or None after MAX_TRIES_PER_LAG random tries"""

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
    """B sequences as tokens, targets, band_id and lag arrays [B, T], all randomness from rng"""

    _check_config(cfg)
    B = batch_size
    T = cfg.seq_len
    N = cfg.n_pairs

    # random filler everywhere, pairs are written over it below
    tokens = rng.integers(FILLER_MIN, FILLER_MAX + 1, size=(B, T), dtype=np.int64)
    targets = np.full((B, T), IGNORE_INDEX, dtype=np.int64)
    band_id = np.full((B, T), -1, dtype=np.int64)
    lag = np.full((B, T), -1, dtype=np.int64)

    # band of each pair, within = N/m per band, between = one band per sequence
    band_ids = np.asarray(cfg.band_ids, dtype=np.int64)
    if cfg.mixture == "within":
        pair_bands = np.tile(np.repeat(band_ids, N // len(band_ids)), (B, 1))
    else:
        pair_bands = np.repeat(rng.choice(band_ids, size=B)[:, None], N, axis=1)

    bands = np.asarray(cfg.bands, dtype=np.int64)
    lo, hi = bands[pair_bands, 0], bands[pair_bands, 1]

    # lags, keys and values for every pair
    lags = _sample_lags(rng, lo, hi)
    keys = _sample_keys(cfg, pair_bands, rng)
    values = rng.integers(VALUE_MIN, VALUE_MAX + 1, size=(B, N), dtype=np.int64)

    # first write position for every pair, retries are drawn only when needed
    first_try = np.floor(rng.random((B, N)) * (T - lags - 1)).astype(np.int64)
    order = np.argsort(-lags, axis=1, kind="stable")  # longest lags first
    write_pos = np.empty((B, N), dtype=np.int64)
    final_lag = lags.copy()

    # place the pairs of each sequence one at a time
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
                    # no free position, resample the lag from the same band
                    n_resamples += 1
                    if n_resamples > MAX_LAG_RESAMPLES:
                        raise RuntimeError(f"couldn't place pair {i} of sequence {b} (n_pairs={N} too large for seq_len={T}?)")
                    current_lag = int(_sample_lags(rng, lo[b, i], hi[b, i]))
                    p = _retry_placement(rng, occupied, current_lag, T)

            q = p + current_lag
            occupied[p] = occupied[p + 1] = occupied[q] = occupied[q + 1] = 1
            write_pos[b, i] = p
            final_lag[b, i] = current_lag

    # write each pair, key and value at the write and again at the query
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
    """The fixed test set of a condition and its SHA-256, which tests/fixtures pins"""

    batch = make_batch(cfg, n, np.random.default_rng(TEST_SEED_OFFSET + condition_id))
    digest = hashlib.sha256(batch["tokens"].tobytes() + batch["targets"].tobytes()).hexdigest()
    return batch, digest
