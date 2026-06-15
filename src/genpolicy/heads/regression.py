"""Deterministic MSE regression baseline.

This is the "averaging collapse" exhibit.  It learns a single action per obs by
minimizing E||a_pred - a||^2, whose minimizer is the *conditional mean*.  When the
expert is bimodal (go left OR right), the mean is the invalid average (drive
straight into the obstacle).  NFE is always 1 -- there is no iterative process.
"""
from __future__ import annotations

import torch

from ..nets import make_backbone
from .base import GenerativeHead


class RegressionHead(GenerativeHead):
    family = "regression"

    def __init__(self, dim_act, dim_obs, hidden=256, n_blocks=4, backbone="mlp", action_dim=None):
        super().__init__(dim_act, dim_obs)
        self.net = make_backbone(dim_act, dim_obs, backbone=backbone, action_dim=action_dim,
                                 hidden=hidden, n_blocks=n_blocks)

    def _predict(self, cond):
        z = torch.zeros(cond.shape[0], self.dim_act, device=cond.device)
        t = torch.zeros(cond.shape[0], device=cond.device)
        return self.net(z, t, cond)

    def loss(self, x1, cond):
        return ((self._predict(cond) - x1) ** 2).mean()

    @torch.no_grad()
    def sample(self, cond, nfe: int = 1, **kw):
        return self._predict(cond)

    def nfe_grid(self):
        return [1]
