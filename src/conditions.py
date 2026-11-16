"""The fixed list of task conditions, each with a permanent ID.

A condition is one version of the task: which lag bands are used, how they are mixed, and whether
keys are cued by band. The test set of a condition is generated from the random seed
2_000_000 + condition_id, so the IDs are part of the pre-registration: never renumber or reuse an
ID, only append new conditions at the end.

n_pairs (the load N) is not part of a condition, because the pilot chose it later. The pinned
test-set hashes are therefore keyed by both the condition and N.
"""
from tasks import DEFAULT_BANDS, TaskConfig

# the two short lag bands of the CPU smoke run (configs/exp/cpu_smoke.yaml)
SMOKE_BANDS = [(10, 14), (24, 32)]

# id: (name, seq_len, bands, band_ids, mixture, key_cue)
CONDITIONS = {
    0: ("mtr_m1", 1280, DEFAULT_BANDS, [3], "within", True),
    1: ("mtr_m2", 1280, DEFAULT_BANDS, [0, 7], "within", True),
    2: ("mtr_m4", 1280, DEFAULT_BANDS, [0, 2, 5, 7], "within", True),
    3: ("mtr_m8", 1280, DEFAULT_BANDS, [0, 1, 2, 3, 4, 5, 6, 7], "within", True),
    4: ("mtr_b0", 1280, DEFAULT_BANDS, [0], "within", True),
    5: ("mtr_b7", 1280, DEFAULT_BANDS, [7], "within", True),
    6: ("mtr_m4_between", 1280, DEFAULT_BANDS, [0, 2, 5, 7], "between", True),
    7: ("mtr_m4_uncued", 1280, DEFAULT_BANDS, [0, 2, 5, 7], "within", False),
    8: ("cpu_smoke", 128, SMOKE_BANDS, [0, 1], "within", True),
}


def condition_config(condition_id: int, n_pairs: int) -> TaskConfig:
    """TaskConfig of a registered condition at load n_pairs."""
    _, seq_len, bands, band_ids, mixture, key_cue = CONDITIONS[condition_id]
    return TaskConfig(seq_len=seq_len, bands=[tuple(b) for b in bands], band_ids=list(band_ids),
                      n_pairs=n_pairs, mixture=mixture, key_cue=key_cue)


def condition_name(condition_id: int) -> str:
    """Registry name of a condition, e.g. 'mtr_m4'."""
    return CONDITIONS[condition_id][0]


def condition_id_for(cfg: TaskConfig) -> int:
    """Look up the registered condition matching a TaskConfig (everything except n_pairs).

    Raises KeyError if the task is not registered, so a run can never be scored on a test set
    that was not fixed in advance.
    """
    key = (cfg.seq_len, [tuple(b) for b in cfg.bands], list(cfg.band_ids), cfg.mixture, cfg.key_cue)
    for cid, (_, seq_len, bands, band_ids, mixture, key_cue) in CONDITIONS.items():
        if key == (seq_len, [tuple(b) for b in bands], list(band_ids), mixture, key_cue):
            return cid
    raise KeyError(f"no registered condition matches {cfg}; add one to src/conditions.py")
