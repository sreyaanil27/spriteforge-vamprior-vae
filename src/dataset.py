"""Torch Dataset wrapper around the procedural sprite generator, with a
train/val/test split that is identical across runs for fair benchmarking."""

from __future__ import annotations
import os, sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_HERE, "data"))
from sprite_generator import build_dataset, NUM_CLASSES, ITEM_TYPES  # noqa: E402


class SpriteDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def get_splits(n_per_class: int = 1500, size: int = 32, seed: int = 0,
               val_frac: float = 0.1, test_frac: float = 0.1):
    """Return (train_ds, val_ds, test_ds). Split is deterministic in `seed`."""
    X, y = build_dataset(n_per_class=n_per_class, size=size, seed=seed)
    n = len(y)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    test = SpriteDataset(X[:n_test], y[:n_test])
    val = SpriteDataset(X[n_test:n_test + n_val], y[n_test:n_test + n_val])
    train = SpriteDataset(X[n_test + n_val:], y[n_test + n_val:])
    return train, val, test


def get_loaders(batch_size: int = 128, **kw):
    train, val, test = get_splits(**kw)
    mk = lambda ds, sh: DataLoader(ds, batch_size=batch_size, shuffle=sh,
                                   num_workers=0, drop_last=sh)
    return mk(train, True), mk(val, False), mk(test, False)
