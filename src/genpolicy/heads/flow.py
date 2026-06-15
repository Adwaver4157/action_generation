"""Flow-matching head (rectified flow / conditional flow matching).

t in [0,1]:  x_0 ~ N(0, I) is noise (t=0), x_1 is data (t=1).  The straight-path
coupling gives a constant target velocity v = x_1 - x_0 along
    x_t = (1 - t) x_0 + t x_1 .
The net regresses that velocity; sampling integrates dx/dt = v_theta from 0 to 1.

`nfe` is the requested *evaluation budget*.  Euler spends 1 eval/step, so it runs
`nfe` steps.  Heun is 2nd order and spends 2 evals/step, so it runs `nfe//2` steps
to consume the same budget; `actual_nfe(nfe, "heun")` reports the true eval count.
"""
from __future__ import annotations

import torch

from ..nets import make_backbone
from .base import GenerativeHead


class FlowHead(GenerativeHead):
    family = "flow"

    def __init__(self, dim_act, dim_obs, hidden=256, n_blocks=4, backbone="mlp", action_dim=None):
        super().__init__(dim_act, dim_obs)
        self.net = make_backbone(dim_act, dim_obs, backbone=backbone, action_dim=action_dim,
                                 hidden=hidden, n_blocks=n_blocks)

    def velocity(self, x, t, cond):
        return self.net(x, t, cond)

    # ------------------------------------------------------------------ #
    def loss(self, x1, cond):
        B = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand(B, 1, device=x1.device)
        xt = (1 - t) * x0 + t * x1
        target = x1 - x0
        pred = self.velocity(xt, t.squeeze(-1), cond)
        return ((pred - target) ** 2).mean()

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def sample(self, cond, nfe: int = 10, sampler: str = "euler", **kw):
        B = cond.shape[0]
        dev = cond.device
        x = torch.randn(B, self.dim_act, device=dev)
        if sampler == "heun":
            n_steps = max(1, nfe // 2)
        else:
            n_steps = max(1, nfe)
        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=dev)
        for i in range(n_steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = (t1 - t0)
            v0 = self.velocity(x, t0.expand(B), cond)
            if sampler == "heun":  # 2nd-order (trapezoidal) correction
                x_euler = x + dt * v0
                v1 = self.velocity(x_euler, t1.expand(B), cond)
                x = x + dt * 0.5 * (v0 + v1)
            else:
                x = x + dt * v0
        # shared terminal clamp (identical box used by every head) so no method
        # gains from emitting out-of-distribution extreme actions.
        return x.clamp(-1.5, 1.5)

    def actual_nfe(self, nfe: int, sampler: str = "euler") -> int:
        # true network evaluations: Heun spends 2 per step over nfe//2 steps.
        return 2 * max(1, nfe // 2) if sampler == "heun" else max(1, nfe)

    def nfe_grid(self):
        return [1, 2, 5, 10, 50, 100]
