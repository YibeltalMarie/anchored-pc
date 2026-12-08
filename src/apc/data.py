"""MNIST loading, the fixed training and validation split, and batch order.

Spec decisions (Section 7):
  * 60,000 training images split into 55,000 training and 5,000 validation
    images with split seed 2026.
  * Pixels scaled to [0, 1] and flattened to 784 values.
  * Batch order for run seed s comes from a generator seeded with 1000 + s.
  * Probe and check batches are drawn from the training split with seed 7.
  * The 10,000 test images are used once, at the final evaluation (13.3).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

SPLIT_SEED = 2026
N_VAL = 5000
BATCH_SEED_OFFSET = 1000
CHECK_SEED = 7

@dataclass
class Split:
    """One part of the data, already on its device."""

    x: torch.Tensor    # (N, 784) float32 pixels in [0, 1]
    y: torch.Tensor    # (N,) int64 labels 0 to 9
    idx: torch.Tensor  # (N,) positions in the original MNIST file, for traceability

    def __len__(self) -> int:
        return len(self.y)


def _load_mnist(root: str | Path, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    from torchvision.datasets import MNIST

    ds = MNIST(root=str(root), train=train, download=True)
    x = ds.data.reshape(len(ds.data), -1).to(torch.float32) / 255.0
    y = ds.targets.to(torch.int64)
    return x, y


def load_train_val(root: str | Path, device: str | torch.device = "cpu") -> tuple[Split, Split]:
    """Return the training and validation splits on the given device."""
    x, y = _load_mnist(root, train=True)
    gen = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(len(y), generator=gen)
    val_idx, train_idx = perm[:N_VAL], perm[N_VAL:]

    def make(idx: torch.Tensor) -> Split:
        return Split(x[idx].to(device), y[idx].to(device), idx)

    return make(train_idx), make(val_idx)


def load_test(root: str | Path, device: str | torch.device = "cpu", *,
              confirm_final_evaluation: bool = False) -> Split:
    """Return the test set. Only the final evaluation may call this (Section 13.3)."""
    if not confirm_final_evaluation:
        raise RuntimeError(
            "The test set is reserved for the single final evaluation. "
            "Pass confirm_final_evaluation=True only there."
        )
    x, y = _load_mnist(root, train=False)
    return Split(x.to(device), y.to(device), torch.arange(len(y)))


class BatchStream:
    """Endless shuffled batches whose order is fixed by the run seed.

    Each pass over the data uses a new shuffle from the same generator, and a
    final batch smaller than batch_size is dropped. 200 updates of 128 images
    use 25,600 images, so the core study stays inside the first pass.
    """

    def __init__(self, split: Split, batch_size: int, seed: int):
        if batch_size > len(split):
            raise ValueError("batch_size is larger than the split")
        self.split = split
        self.batch_size = batch_size
        self.gen = torch.Generator().manual_seed(BATCH_SEED_OFFSET + seed)
        self._perm: torch.Tensor | None = None
        self._pos = 0

    def __iter__(self) -> "BatchStream":
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(self.split)
        if self._perm is None or self._pos + self.batch_size > n:
            self._perm = torch.randperm(n, generator=self.gen).to(self.split.x.device)
            self._pos = 0
        idx = self._perm[self._pos:self._pos + self.batch_size]
        self._pos += self.batch_size
        return self.split.x[idx], self.split.y[idx]

    

def fixed_batches(split: Split, n_batches: int = 10, batch_size: int = 128,
                  seed: int = CHECK_SEED) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The fixed batches used by the equivalence and identity checks (Section 9.3)."""
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(split), generator=gen)[: n_batches * batch_size]
    perm = perm.to(split.x.device)
    return [(split.x[idx], split.y[idx]) for idx in perm.split(batch_size)]