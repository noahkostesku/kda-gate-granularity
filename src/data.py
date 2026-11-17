"""
Training batches that depend only on (seed, step), loaded in the background.

The batch for step s is always built from the same random generator, rng([seed, s]), so it is the
same whatever the number of loader workers and after a run is stopped and resumed.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tasks import TaskConfig, make_batch


class StepBatches(Dataset):
    """Dataset where item `step` is the whole training batch of that step"""

    def __init__(self, task: TaskConfig, batch_size: int, seed: int):
        self.task, self.batch_size, self.seed = task, batch_size, seed

    def __getitem__(self, step: int) -> dict[str, torch.Tensor]:
        """The batch of one step as torch tensors"""

        batch = make_batch(self.task, self.batch_size, np.random.default_rng([self.seed, step]))
        return {k: torch.from_numpy(v) for k, v in batch.items()}


def step_loader(task: TaskConfig, batch_size: int, seed: int, start_step: int, end_step: int, num_workers: int = 0, pin_memory: bool = False) -> DataLoader:
    """Batches for steps start_step to end_step - 1 in order, prefetched by workers if num_workers > 0"""
    
    return DataLoader(
        StepBatches(task, batch_size, seed),
        batch_size=None,  # each item is already a batch
        sampler=range(start_step, end_step),
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )
