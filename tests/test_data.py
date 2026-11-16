"""Prefetching is deterministic: the batch for (seed, step) is the same for any worker count."""
import numpy as np
import pytest

from data import step_loader
from tasks import TaskConfig, make_batch
from test_train import tiny_config
from train import train

TASK = TaskConfig(seq_len=128, bands=[(10, 14), (24, 32)], band_ids=[0, 1], n_pairs=8)


def expected(seed, step, batch_size=4):
    return make_batch(TASK, batch_size, np.random.default_rng([seed, step]))


# workers spawn slowly on macOS (~5 s each), so not the full cross product
@pytest.mark.parametrize("num_workers,start_step", [(0, 0), (0, 3), (2, 0), (3, 3)])
def test_loader_matches_step_seeded_batches(num_workers, start_step):
    loader = step_loader(TASK, 4, seed=7, start_step=start_step, end_step=11,
                         num_workers=num_workers)
    batches = list(loader)
    assert len(batches) == 11 - start_step
    for step, batch in zip(range(start_step, 11), batches):
        want = expected(7, step)
        assert set(batch) == set(want)
        for key, value in want.items():
            np.testing.assert_array_equal(batch[key].numpy(), value)


def test_training_is_identical_with_and_without_workers(tmp_path):
    losses = {}
    for workers in [0, 2]:
        cfg = tiny_config(tmp_path / f"w{workers}")
        cfg["train"].update(steps=5, data_workers=workers)
        result = train(cfg)
        losses[workers] = result["val_curve"], result["train_loss_final"]
        assert result["data_workers"] == workers and result["data_wait_s_per_step"] >= 0
    assert losses[0] == losses[2]
