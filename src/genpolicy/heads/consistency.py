"""Few-step head via consistency distillation from a flow teacher.

We distill a trained rectified-flow ODE into a consistency map f_theta(x, t) that
jumps directly to the data endpoint, enabling NFE in {1, 2, 4}.  This is the
"少ステップ蒸留" of PLAN 2.1.3 -- the few-step model *inherits* the teacher's
trajectory, which is exactly why the talk frames "few-step = distilled from flow".

Parameterization (boundary-consistent at the data end t=1):
    f_theta(x, t) = x + (1 - t) * F_theta(x, t)        =>  f(x, 1) = x .

Distillation (Song et al. 2023, adapted to the flow time convention):
  * sample a segment [t_n, t_{n+1}] on a time grid, point x_{t_n} on the path,
  * take one teacher Euler step to x_{t_{n+1}},
  * match f_theta(x_{t_n}, t_n) to a stop-grad EMA target f_{theta^-}(x_{t_{n+1}}, t_{n+1}).
"""
from __future__ import annotations

import copy

import torch

from ..nets import make_backbone
from .base import GenerativeHead
from .flow import FlowHead


class ConsistencyHead(GenerativeHead):
    family = "consistency"

    def __init__(self, dim_act, dim_obs, hidden=256, n_blocks=4,
                 n_segments=18, ema_decay=0.95, backbone="mlp", action_dim=None):
        super().__init__(dim_act, dim_obs)
        self.net = make_backbone(dim_act, dim_obs, backbone=backbone, action_dim=action_dim,
                                 hidden=hidden, n_blocks=n_blocks)
        self.target_net = copy.deepcopy(self.net)
        for p in self.target_net.parameters():
            p.requires_grad_(False)
        self.n_segments = n_segments
        self.ema_decay = ema_decay
        self._teacher_ref = ()  # hidden from nn.Module registration

    # ---- teacher wiring (kept out of the module tree so it isn't trained/saved) ----
    def set_teacher(self, teacher: FlowHead):
        teacher = teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self._teacher_ref = (teacher,)

    def teacher_on(self, device) -> FlowHead:
        """Return the (frozen) teacher, lazily moved onto `device`.

        The teacher is hidden from nn.Module registration so it is neither trained
        nor saved, which means `.to()` does not reach it -- we move it on demand.
        """
        if not self._teacher_ref:
            raise RuntimeError("ConsistencyHead.set_teacher(flow) must be called before training")
        t = self._teacher_ref[0]
        if next(t.parameters()).device != device:
            t.to(device)
        return t

    # ------------------------------------------------------------------ #
    def f(self, net, x, t, cond):
        """Consistency map: jump from (x, t) to the data endpoint estimate."""
        t_col = t.reshape(-1, 1)
        return x + (1 - t_col) * net(x, t, cond)

    def loss(self, x1, cond):
        B = x1.shape[0]
        dev = x1.device
        # Continuous segment times t_n ~ U(0, 1-dt), t_{n+1}=t_n+dt (dt=1/N is the
        # teacher Euler step size).  Sampling continuously -- rather than snapping to
        # an n/N grid -- means f is optimized at EVERY time the sampler may query
        # (e.g. the NFE=4 sampler's t=0.25, 0.75), removing the off-grid gap.
        N = self.n_segments
        dt = 1.0 / N
        t_n = torch.rand(B, device=dev) * (1.0 - dt)
        t_np1 = t_n + dt
        x0 = torch.randn_like(x1)
        xt = (1 - t_n.unsqueeze(-1)) * x0 + t_n.unsqueeze(-1) * x1
        # one teacher Euler step forward (toward data)
        with torch.no_grad():
            v = self.teacher_on(x1.device).velocity(xt, t_n, cond)
            xt_next = xt + (t_np1 - t_n).unsqueeze(-1) * v
            target = self.f(self.target_net, xt_next, t_np1, cond)
        pred = self.f(self.net, xt, t_n, cond)
        return ((pred - target) ** 2).mean()

    @torch.no_grad()
    def ema_update(self):
        for tp, p in zip(self.target_net.parameters(), self.net.parameters()):
            tp.mul_(self.ema_decay).add_(p, alpha=1 - self.ema_decay)
        for tb, b in zip(self.target_net.buffers(), self.net.buffers()):
            tb.copy_(b)

    def on_train_step_end(self):
        self.ema_update()

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def sample(self, cond, nfe: int = 1, **kw):
        B = cond.shape[0]
        dev = cond.device
        x0 = torch.randn(B, self.dim_act, device=dev)
        t0 = torch.zeros(B, device=dev)
        x_hat = self.f(self.net, x0, t0, cond)
        k = max(1, nfe)
        for i in range(1, k):
            t_i = float(i) / k  # intermediate re-noising time in (0,1)
            z = torch.randn_like(x_hat)
            x_t = (1 - t_i) * z + t_i * x_hat
            t_vec = torch.full((B,), t_i, device=dev)
            x_hat = self.f(self.net, x_t, t_vec, cond)
        return x_hat.clamp(-1.5, 1.5)  # shared terminal clamp (same box as every head)

    def nfe_grid(self):
        return [1, 2, 4]
