"""Small shared utilities: seeding, device, EMA, normalization."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed python / numpy / torch (CPU+CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class EMA:
    """Exponential moving average of model parameters (used at eval time).

    EMA materially stabilizes diffusion/flow policies, so we apply it *identically*
    to every head to keep the comparison fair.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module, decay: float | None = None) -> None:
        d = self.decay if decay is None else decay
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                s.copy_(v)

    def copy_to(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)

    def state_dict(self):
        return self.shadow


@dataclass
class Normalizer:
    """Affine normalizer to [-1, 1] computed from data min/max.

    Diffusion/flow assume data roughly in a unit box; we normalize *actions* (and
    optionally observations) with the same statistics for every head.
    """

    lo: np.ndarray
    hi: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, margin: float = 1e-3) -> "Normalizer":
        lo = x.min(axis=0) - margin
        hi = x.max(axis=0) + margin
        # guard against degenerate (constant) dims
        span = hi - lo
        hi = np.where(span < 1e-6, lo + 1.0, hi)
        return cls(lo=lo.astype(np.float32), hi=hi.astype(np.float32))

    def normalize(self, x):
        lo, hi = self._as(x)
        return 2.0 * (x - lo) / (hi - lo) - 1.0

    def unnormalize(self, x):
        lo, hi = self._as(x)
        return (x + 1.0) * 0.5 * (hi - lo) + lo

    def _as(self, x):
        if isinstance(x, torch.Tensor):
            lo = torch.as_tensor(self.lo, device=x.device, dtype=x.dtype)
            hi = torch.as_tensor(self.hi, device=x.device, dtype=x.dtype)
            return lo, hi
        return self.lo, self.hi
