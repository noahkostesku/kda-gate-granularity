import numpy as np
from dataclasses import dataclass, field
import hashlib

# vocab
PAD_TOKEN = 0
FILLER_MIN, FILLER_MAX = 1,32
KEY_MIN, KEY_MAX = 33,1056
VALUE_MIN, VALUE_MAX = 1057,1312
VOCAB_SIZE = 1313

# bands 
DEFAULT_BANDS: list[tuple[int, int]]= [
    (16,22),     #b0 
    (28, 39),    #b1
    (48, 67),    #b2
    (82, 116),   #b3
    (141, 200),  #b4
    (244, 344),  #b5
    (420, 594),  #b6
    (724, 1024), #b7
]


@dataclass 
class TaskConfig:
    seq_len : int = 1280
    bands : list[tuple[int, int]] = field(default_factory=lambda: list(DEFAULT_BANDS))
    band_ids : list[int] = field(default_factory=lambda: [0, 2, 5, 7])
    n_pairs: int =32
    mixture: str = "within"


def make_batch(
        cfg: TaskConfig,
        batch_size: int,
        rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Returns
         tokens  int64 [B, T]  model input
         targets int64 [B, T]  value token at scored positions, -100 elsewhere
         band_id int64 [B, T]  band index at scored positions, -1 elsewhere
         lag     int64 [B, T]  lag at scored positions, -1 elsewhere
    """
    B = batch_size
    T = cfg.seq_len
    N = cfg.n_pairs

    tokens = rng.integers(1,33, size=(B,T), dtype=np.int64)
    targets = np.full((B,T),-100, dtype=np.int64)
    band_id = np.full((B,T),-1, dtype=np.int64)
    lag = np.full((B,T),-1, dtype=np.int64)

    # build each sequence, for within: repeat band ids and shuffle them. for between: randomly choose one.
    for b in range(B):
        if cfg.mixture =="within":
            if N % len(cfg.band_ids) != 0:
                raise ValueError("n_pairs must be divisible by number of bands")

            pairs_per_band = N // len(cfg.band_ids)

            pair_bands = np.repeat(cfg.band_ids, pairs_per_band)
            rng.shuffle(pair_bands)
        elif cfg.mixture == 'between':
            chosen_band = rng.choice(cfg.band_ids)
            pair_bands = np.full(N, chosen_band, dtype=np.int64)
        else:
            raise ValueError("mixture must be 'within' or 'between'")

        # sample a lag for every pair
        lags = np.empty(N, dtype=np.int64)

        for i, bid in enumerate(pair_bands):
            lo, hi = cfg.bands[int(bid)]
            sampled = np.exp(rng.uniform(np.log(lo), np.log(hi)))
            lags[i] = int(np.clip(round(sampled), lo, hi))

        # generate keys and values
        keys = rng.choice(np.arange(KEY_MIN, KEY_MAX),size = N, replace=False)
        values = rng.integers(VALUE_MIN, VALUE_MAX, size=N, dtype=np.int64)

        # track occupied token positions
        occupied = np.zeros(T, dtype=bool)

        #longest lags first
        order = np.argsort(-lags)

        for i in order:
            bid = int(pair_bands[i])
            current_lag = int(lags[i])
            placed = False

            while not placed:
                #try up to 1000 write positions
                for _ in range(1000):
                    max_p = T - current_lag - 2
                    if max_p < 0:
                        break

                    p = int(rng.integers(0, max_p+1))
                    q = p + current_lag
                    positions = [p, p+1, q, q+1]

                    if not occupied[positions].any():
                        key = int(keys[i])
                        value = int(values[i])

                        tokens[b, p] = key
                        tokens[b, p+1] = value

                        tokens[b,q] = key
                        tokens[b, q+1] = value

                        occupied[positions] = True

                        targets[b,q] = value
                        band_id[b,q] = bid
                        lag[b,q] = current_lag

                        placed =True
                        break
        
                if not placed: # then u need to resample the lag from the same band
                    lo, hi = cfg.bands[bid]
                    sampled = np.exp(rng.uniform(np.log(lo), np.log(hi)))
                    current_lag = int(np.clip(round(sampled), lo, hi))
    
    return {
        "tokens": tokens,
        "targets": targets,
        "band_id": band_id,
        "lag": lag
    }


def make_test_set(cfg: TaskConfig, condition_id: int, n:int = 2000):
    # create fixed rng
    seed = 2_000_000 + condition_id
    rng = np.random.default_rng(seed)

    # generate the fixed test set
    batch = make_batch(cfg, n, rng)

    # create test set hash
    data = batch['tokens'].tobytes() + batch['targets'].tobytes()
    digest = hashlib.sha256(data).hexdigest()

    return batch, digest