"""Small helpers: seeding, image grids, checkpoint IO."""

from __future__ import annotations
import os, random
import numpy as np
import torch


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_grid(imgs: torch.Tensor, nrow: int = 8):
    """imgs (N,3,H,W) in [0,1] -> single (H', W', 3) numpy array for plotting."""
    from torchvision.utils import make_grid
    g = make_grid(imgs.clamp(0, 1), nrow=nrow, padding=1, pad_value=1.0)
    return g.permute(1, 2, 0).cpu().numpy()


def save_ckpt(model, path, meta=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "kind": model.name,
                "meta": meta or {}}, path)
