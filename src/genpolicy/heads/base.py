"""GenerativeHead interface: the one seam every method plugs into.

A head owns a `CondMLP` backbone and defines only two things:
  * loss(x1, cond)        -- the training objective on clean actions x1
  * sample(cond, nfe)     -- draw actions, with NFE (function evaluations) controlled

`nfe_grid()` lists the NFE values that make sense for the head's sweep, and
`actual_nfe(nfe, sampler)` reports the *actual* number of network evaluations a
given setting costs (e.g. Heun spends 2 per step) so the Pareto axis is honest.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import torch
import torch.nn as nn


class GenerativeHead(nn.Module, ABC):
    family: str = "base"

    def __init__(self, dim_act: int, dim_obs: int):
        super().__init__()
        self.dim_act = dim_act
        self.dim_obs = dim_obs

    @abstractmethod
    def loss(self, x1: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Scalar training loss on clean (normalized) actions x1 given cond."""

    @abstractmethod
    @torch.no_grad()
    def sample(self, cond: torch.Tensor, nfe: int, **kw) -> torch.Tensor:
        """Return samples [B, dim_act] using approximately `nfe` net evaluations."""

    def nfe_grid(self) -> List[int]:
        """NFE values to sweep at evaluation time."""
        return [1, 2, 5, 10, 50, 100]

    def actual_nfe(self, nfe: int, sampler: str = "auto") -> int:
        """Real number of network evaluations for a requested nfe (default: identity)."""
        return nfe

    def trainable_parameters(self):
        """Parameters the optimizer should touch (excludes frozen target/teacher nets)."""
        return [p for p in self.parameters() if p.requires_grad]

    def on_train_step_end(self):
        """Hook after each optimizer step (e.g. consistency EMA target update)."""

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device
