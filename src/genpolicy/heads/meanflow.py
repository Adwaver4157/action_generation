"""MeanFlow head: a from-scratch few-step generative policy (NFE=1 capable).

Unlike `consistency` (which DISTILLS a trained flow teacher), MeanFlow trains a single
network to predict the *average* velocity over a time interval, directly from data --
no teacher.  This is the PLAN 2.5 "MeanFlow 1-step" head; having BOTH it and the
distilled consistency head lets the talk show whether the NFE=1 conclusion is an
artifact of one few-step recipe (the "1ステップ化は手法依存" risk in PLAN 2.5).

Convention (same straight path as FlowHead): x_0 ~ N(0, I) is noise at t=0, x_1 is
data at t=1, x_t = (1 - t) x_0 + t x_1, instantaneous velocity v = x_1 - x_0.

Average velocity, anchored at the START point x_s of an interval [s, e] (s <= e):

    u(x_s, s, e) := (1 / (e - s)) ∫_s^e v(x_τ, τ) dτ    =>    x_e = x_s + (e - s) u .

The MeanFlow identity (Geng et al. 2025, here in the forward / start-anchored time
convention -- equivalent under the time reversal τ = 1 - t_paper):

    u(x_s, s, e) = v(x_s, s) + (e - s) * d/ds u(x_s, s, e),

with the total time-derivative  d/ds u = ∂_x u · v + ∂_s u  obtained as a
Jacobian-vector product with tangent (v, 1).  The boundary s = e gives u = v (plain
flow matching), so a fraction `p_flow_ratio` of each batch is trained at s = e to
anchor the field.  The target is stop-grad, as in standard MeanFlow.  The JVP target
is a bootstrap, so it needs enough flow-matching anchoring to stay stable -- empirically
`p_flow_ratio` ~ 0.75 gives a calibrated, ~NFE-invariant field (lower ratios overshoot).

Sampling integrates  x_{s_{i+1}} = x_{s_i} + (s_{i+1} - s_i) u(x_{s_i}, s_i, s_{i+1}).
NFE=1 is the single jump  x_1 = x_0 + u(x_0, 0, 1)  -- one network evaluation.
"""
from __future__ import annotations

import torch
import torch.autograd.functional as AF

from ..nets import make_backbone
from .base import GenerativeHead


class MeanFlowHead(GenerativeHead):
    family = "meanflow"

    def __init__(self, dim_act, dim_obs, hidden=256, n_blocks=4, backbone="mlp",
                 action_dim=None, p_flow_ratio=0.75, adaptive_p=0.5, time_logit_std=1.0):
        super().__init__(dim_act, dim_obs)
        # two_times=True: the backbone consumes the interval endpoints (s, e).
        self.net = make_backbone(dim_act, dim_obs, backbone=backbone, action_dim=action_dim,
                                 hidden=hidden, n_blocks=n_blocks, two_times=True)
        self.p_flow_ratio = p_flow_ratio
        # MeanFlow stabilization (Geng et al. 2025): the JVP target is a bootstrap, so
        # an ADAPTIVE L2 loss (relative error, stop-grad denom) keeps a few hard samples
        # from dominating and diverging the field.  Without it, naive-MSE MeanFlow gets
        # WORSE with more steps.
        #
        # Time sampling controls an NFE=1 trade-off (sweep: scripts/tune_meanflow.py).
        # NFE=1 evaluates the FULL interval u(x0,0,1).  `time_logit_std>0` (logit-normal)
        # concentrates (s,e) in the interior -> well-CALIBRATED on unimodal data (NFE=1 std
        # tracks sigma, ~NFE-invariant) but the full-interval jump is under-trained, so
        # multimodal NFE=1 mode-coverage is weak.  `time_logit_std=0` (uniform) trains wide
        # intervals -> ~2x better MULTIMODAL NFE=1 success (toy mean 0.21->0.46; arc
        # 0.10->0.96) BUT OVERSHOOTS the variance on unimodal data.  So the default stays
        # logit-normal (calibration / unimodal sims like Lift/Can); set time_logit_std=0
        # when NFE=1 multimodal coverage matters more than calibration.
        self.adaptive_p = adaptive_p
        self.time_logit_std = time_logit_std

    def avg_velocity(self, x, s, e, cond):
        """Average-velocity field u(x, s, e); `s` is the primary time, `e` the target."""
        return self.net(x, s, cond, t2=e)

    def _sample_interval(self, B, dev):
        """Two times in (0,1), returned sorted as (s<=e). Uniform by default (std=0);
        logit-normal (interior-concentrated) when time_logit_std>0."""
        if self.time_logit_std > 0:
            uu = torch.sigmoid(torch.randn(B, 2, device=dev) * self.time_logit_std)
        else:
            uu = torch.rand(B, 2, device=dev)
        return uu.min(dim=1).values, uu.max(dim=1).values

    # ------------------------------------------------------------------ #
    def loss(self, x1, cond):
        B = x1.shape[0]
        dev = x1.device
        x0 = torch.randn_like(x1)
        v = x1 - x0                                       # instantaneous (CFM) velocity
        s, e = self._sample_interval(B, dev)              # interval [s, e], s <= e
        # anchor a fraction at s == e  => target reduces to plain flow matching (u = v)
        anchor = torch.rand(B, device=dev) < self.p_flow_ratio
        s = torch.where(anchor, e, s)
        xs = (1 - s).unsqueeze(-1) * x0 + s.unsqueeze(-1) * x1   # point on the path at time s

        # du/ds along the path = JVP of u(., ., e) wrt (xs, s) with tangent (v, 1).
        def g(z, s_):
            return self.avg_velocity(z, s_, e, cond)

        _, du_ds = AF.jvp(g, (xs, s), (v, torch.ones_like(s)), create_graph=False)
        u_tgt = (v + (e - s).unsqueeze(-1) * du_ds).detach()      # stop-grad target

        pred = self.avg_velocity(xs, s, e, cond)
        err2 = ((pred - u_tgt) ** 2).mean(dim=-1)                  # [B] per-sample MSE
        # adaptive (relative) weighting: w = 1 / (err2 + eps)^p, stop-grad on w
        w = 1.0 / (err2.detach() + 1e-3) ** self.adaptive_p
        return (w * err2).mean()

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def sample(self, cond, nfe: int = 1, **kw):
        B = cond.shape[0]
        dev = cond.device
        x = torch.randn(B, self.dim_act, device=dev)        # x_0 noise at s = 0
        k = max(1, nfe)
        ts = torch.linspace(0.0, 1.0, k + 1, device=dev)
        for i in range(k):
            s = ts[i].expand(B)
            e = ts[i + 1].expand(B)
            u = self.avg_velocity(x, s, e, cond)
            x = x + (e - s).unsqueeze(-1) * u
        # shared terminal clamp (same box as every head) so no method gains from
        # emitting out-of-distribution extreme actions.
        return x.clamp(-1.5, 1.5)

    def nfe_grid(self):
        return [1, 2, 4]
