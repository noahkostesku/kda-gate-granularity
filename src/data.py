"""Training batches that depend only on (seed, step), loaded in the background.

The batch for training step s is make_batch(task, B, default_rng([seed, s])). Because the random
generator is rebuilt from (seed, step) every time, the batch is the same no matter how many loader
workers there are, and the same again after a run is stopped and resumed. No global random state
is involved.

A map-style dataset indexed by step, read by a sequential sampler, keeps DataLoader's output in
step order whatever num_workers is.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from tasks import TaskConfig, make_batch


class StepBatches(Dataset):
    """Map-style dataset: item `step` is the whole training batch of that step."""

    def __init__(self, task: TaskConfig, batch_size: int, seed: int):
        self.task, self.batch_size, self.seed = task, batch_size, seed

    def __getitem__(self, step: int) -> dict[str, torch.Tensor]:
        """The batch of one step, as torch tensors (keys as in tasks.make_batch)."""
        batch = make_batch(self.task, self.batch_size, np.random.default_rng([self.seed, step]))
        return {k: torch.from_numpy(v) for k, v in batch.items()}


def step_loader(task: TaskConfig, batch_size: int, seed: int, start_step: int, end_step: int,
                num_workers: int = 0, pin_memory: bool = False) -> DataLoader:
    """Batches for steps start_step .. end_step - 1, in order.

    With num_workers > 0, worker processes build the next batches ahead of time (prefetch), so
    the GPU does not wait for data.
    """
    return DataLoader(
        StepBatches(task, batch_size, seed),
        batch_size=None,  # each item is already a batch
        sampler=range(start_step, end_step),
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )
