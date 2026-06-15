"""Shared network backbone.

*Every* head uses the same `CondMLP` (same width / depth / parameter count), so the
comparison is about the generative process, not capacity.  The backbone maps

    (x, t, cond[, t2])  ->  vector of size dim_act

and is reused to predict noise (diffusion), velocity (flow), the consistency map,
or the average velocity (MeanFlow, which needs the second time `t2`).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 1000.0) -> torch.Tensor:
    """Sinusoidal embedding of a scalar time t in [0,1] -> (B, dim)."""
    t = t.reshape(-1).float()
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1)
    )
    args = t[:, None] * freqs[None, :] * max_period
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class MLP(nn.Module):
    def __init__(self, sizes, act=nn.SiLU, last_act=False):
        super().__init__()
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2 or last_act:
                layers.append(act())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResBlock(nn.Module):
    """Pre-norm residual block with additive (FiLM-style) conditioning."""

    def __init__(self, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.cond = nn.Linear(hidden, hidden)
        self.act = nn.SiLU()

    def forward(self, h, c):
        x = self.norm(h)
        x = self.fc1(x)
        x = self.act(x + self.cond(c))
        x = self.fc2(x)
        return h + x


class CondMLP(nn.Module):
    """Conditional MLP backbone shared by all heads.

    Parameters
    ----------
    two_times : if True, accept a second time input `t2` (MeanFlow uses (r, t)).
    """

    def __init__(
        self,
        dim_act: int,
        dim_obs: int,
        hidden: int = 256,
        n_blocks: int = 4,
        time_dim: int = 64,
        two_times: bool = False,
    ):
        super().__init__()
        self.two_times = two_times
        self.time_dim = time_dim
        self.obs_enc = MLP([dim_obs, hidden, hidden], last_act=True)
        self.t_enc = MLP([time_dim, hidden, hidden], last_act=True)
        self.t2_enc = MLP([time_dim, hidden, hidden], last_act=True) if two_times else None
        self.in_proj = nn.Linear(dim_act, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, dim_act)
        # zero-init the output so training starts as a near-identity / zero field
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, t, cond, t2=None):
        if x.dim() == 1:
            x = x[None, :]
        B = x.shape[0]
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype)
        if t.dim() == 0:
            t = t.expand(B)
        c = self.obs_enc(cond) + self.t_enc(timestep_embedding(t, self.time_dim))
        if self.two_times:
            if t2 is None:
                t2 = torch.zeros_like(t)
            t2 = torch.as_tensor(t2, device=x.device, dtype=x.dtype)
            if t2.dim() == 0:
                t2 = t2.expand(B)
            c = c + self.t2_enc(timestep_embedding(t2, self.time_dim))
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_proj(self.out_norm(h))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class FiLMConvBlock1d(nn.Module):
    """Residual 1D conv block with FiLM (scale/shift) conditioning over time."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel: int = 5):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, padding=pad)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.cond = nn.Linear(cond_dim, out_ch * 2)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, padding=pad)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.SiLU()
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, c):
        h = self.act(self.gn1(self.conv1(x)))
        scale, shift = self.cond(c).chunk(2, dim=-1)
        h = h * (1 + scale[..., None]) + shift[..., None]  # FiLM over the time axis
        h = self.act(self.gn2(self.conv2(h)))
        return h + self.res(x)


class CondConv1D(nn.Module):
    """Temporal 1D-conv backbone (Diffusion-Policy style) over the action chunk.

    The flattened action vector is treated as a sequence of `H = dim_act/action_dim`
    steps with `action_dim` channels; 1D convs share weights across time and give the
    temporal inductive bias an MLP-on-flattened lacks.  Same forward signature as
    CondMLP so heads are backbone-agnostic.
    """

    def __init__(self, dim_act: int, dim_obs: int, action_dim: int,
                 hidden: int = 128, n_blocks: int = 4, time_dim: int = 64, two_times: bool = False):
        super().__init__()
        assert dim_act % action_dim == 0, f"dim_act {dim_act} not divisible by action_dim {action_dim}"
        self.action_dim = action_dim
        self.H = dim_act // action_dim
        self.two_times = two_times
        self.time_dim = time_dim
        self.obs_enc = MLP([dim_obs, hidden, hidden], last_act=True)
        self.t_enc = MLP([time_dim, hidden, hidden], last_act=True)
        self.t2_enc = MLP([time_dim, hidden, hidden], last_act=True) if two_times else None
        self.in_proj = nn.Conv1d(action_dim, hidden, 5, padding=2)
        self.blocks = nn.ModuleList([FiLMConvBlock1d(hidden, hidden, hidden) for _ in range(n_blocks)])
        self.out_gn = nn.GroupNorm(min(8, hidden), hidden)
        self.out_proj = nn.Conv1d(hidden, action_dim, 1)
        self.act = nn.SiLU()
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x, t, cond, t2=None):
        if x.dim() == 1:
            x = x[None, :]
        B = x.shape[0]
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype)
        if t.dim() == 0:
            t = t.expand(B)
        c = self.obs_enc(cond) + self.t_enc(timestep_embedding(t, self.time_dim))
        if self.two_times:
            if t2 is None:
                t2 = torch.zeros_like(t)
            t2 = torch.as_tensor(t2, device=x.device, dtype=x.dtype)
            if t2.dim() == 0:
                t2 = t2.expand(B)
            c = c + self.t2_enc(timestep_embedding(t2, self.time_dim))
        h = x.view(B, self.H, self.action_dim).transpose(1, 2)  # [B, action_dim, H]
        h = self.in_proj(h)
        for blk in self.blocks:
            h = blk(h, c)
        out = self.out_proj(self.act(self.out_gn(h)))           # [B, action_dim, H]
        return out.transpose(1, 2).reshape(B, -1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def make_backbone(dim_act: int, dim_obs: int, backbone: str = "mlp",
                  action_dim: int = None, two_times: bool = False, **kw):
    """Backbone factory: 'mlp' (CondMLP) or 'conv' (CondConv1D temporal)."""
    if backbone == "mlp":
        return CondMLP(dim_act, dim_obs, two_times=two_times, **kw)
    if backbone == "conv":
        if action_dim is None:
            raise ValueError("conv backbone needs action_dim (per-step action width)")
        return CondConv1D(dim_act, dim_obs, action_dim=action_dim, two_times=two_times, **kw)
    raise ValueError(f"unknown backbone {backbone!r} (use 'mlp' or 'conv')")
