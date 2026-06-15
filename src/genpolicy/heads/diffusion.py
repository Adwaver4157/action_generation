"""Diffusion head (DDPM, epsilon-prediction).

One trained model yields the *entire* NFE curve, because DDPM and DDIM are just
two samplers over the same network -- no retraining to change NFE.  That is the
"効率の肝" from PLAN 2.1: a single diffusion model sweeps NFE for free.

Convention: x0 = clean action (normalized), forward process adds noise over
`n_train_steps` with a cosine schedule; the net predicts the noise epsilon.
"""
from __future__ import annotations

import math

import torch

from ..nets import make_backbone
from .base import GenerativeHead


def cosine_alpha_bar(n_steps: int, s: float = 0.008) -> torch.Tensor:
    steps = torch.arange(n_steps + 1, dtype=torch.float64)
    f = torch.cos(((steps / n_steps) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    return ab.clamp(1e-5, 1.0)  # alpha_bar[0..n_steps]


class DiffusionHead(GenerativeHead):
    family = "diffusion"

    def __init__(self, dim_act, dim_obs, hidden=256, n_blocks=4, n_train_steps=100,
                 backbone="mlp", action_dim=None):
        super().__init__(dim_act, dim_obs)
        self.net = make_backbone(dim_act, dim_obs, backbone=backbone, action_dim=action_dim,
                                 hidden=hidden, n_blocks=n_blocks)
        self.n_train_steps = n_train_steps
        ab = cosine_alpha_bar(n_train_steps).float()  # (T+1,)
        self.register_buffer("alpha_bar", ab)

    # ------------------------------------------------------------------ #
    def loss(self, x1, cond):
        B = x1.shape[0]
        t = torch.randint(1, self.n_train_steps + 1, (B,), device=x1.device)
        ab = self.alpha_bar[t].unsqueeze(-1)  # (B,1)
        eps = torch.randn_like(x1)
        xt = ab.sqrt() * x1 + (1 - ab).sqrt() * eps
        tnorm = t.float() / self.n_train_steps
        pred = self.net(xt, tnorm, cond)
        return ((pred - eps) ** 2).mean()

    # ------------------------------------------------------------------ #
    def _respaced_steps(self, nfe: int):
        """Pick `nfe` timesteps spaced over [1, n_train_steps] (descending)."""
        nfe = max(1, min(nfe, self.n_train_steps))
        ts = torch.linspace(self.n_train_steps, 1, nfe).round().long()
        return ts.to(self.alpha_bar.device)

    @torch.no_grad()
    def sample(self, cond, nfe: int = 50, sampler: str = "ddim", eta: float = 0.0, **kw):
        B = cond.shape[0]
        dev = cond.device
        x = torch.randn(B, self.dim_act, device=dev)
        steps = self._respaced_steps(nfe)
        for i in range(len(steps)):
            t = steps[i]
            ab_t = self.alpha_bar[t]
            tnorm = torch.full((B,), float(t) / self.n_train_steps, device=dev)
            eps = self.net(x, tnorm, cond)
            x0 = (x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()
            x0 = x0.clamp(-1.5, 1.5)
            # recompute eps from the clamped x0 so the direction term stays consistent
            eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()
            t_next = steps[i + 1] if i + 1 < len(steps) else torch.tensor(0, device=dev)
            ab_n = self.alpha_bar[t_next] if t_next > 0 else torch.tensor(1.0, device=dev)
            if sampler == "ddpm":
                # ancestral step with the (respaced) posterior variance
                if t_next > 0:
                    sigma = ((1 - ab_n) / (1 - ab_t)).sqrt() * (1 - ab_t / ab_n).sqrt()
                    dir_xt = (1 - ab_n - sigma**2).clamp(min=0).sqrt() * eps
                    x = ab_n.sqrt() * x0 + dir_xt + sigma * torch.randn_like(x)
                else:
                    x = x0
            else:  # ddim (eta=0 deterministic by default)
                sigma = eta * ((1 - ab_n) / (1 - ab_t)).sqrt() * (1 - ab_t / ab_n).sqrt() if t_next > 0 else 0.0
                dir_xt = (1 - ab_n - (sigma**2 if t_next > 0 else 0.0)).clamp(min=0).sqrt() * eps
                noise = sigma * torch.randn_like(x) if (t_next > 0 and eta > 0) else 0.0
                x = ab_n.sqrt() * x0 + dir_xt + noise
        return x

    def nfe_grid(self):
        return [1, 2, 5, 10, 50, 100]
