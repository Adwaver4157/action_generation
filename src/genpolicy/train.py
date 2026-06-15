"""Shared training loop + the TrainedPolicy bundle used at evaluation.

Fairness: every head is trained with the *same* config (steps, batch, optimizer,
EMA, capacity).  The only thing that differs is `head.loss`.  This is the
"探索予算を揃える" mitigation from PLAN 2.5 (symmetric tuning effort).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch

from .heads.base import GenerativeHead
from .utils import EMA, Normalizer


@dataclass
class TrainConfig:
    steps: int = 4000
    batch_size: int = 256
    lr: float = 2e-4
    weight_decay: float = 1e-5
    warmup: int = 200
    ema_decay: float = 0.999
    use_ema: bool = True
    grad_clip: float = 1.0
    log_every: int = 0  # 0 = silent
    device: str = "cuda"


def _lr_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


@dataclass
class TrainedPolicy:
    head: GenerativeHead
    obs_norm: Normalizer
    act_norm: Normalizer
    family: str
    history: list = field(default_factory=list)

    @torch.no_grad()
    def sample_actions(self, obs_raw: np.ndarray, nfe: int, sampler: str = "auto") -> np.ndarray:
        """obs_raw [B, do] -> action samples [B, da] in *raw* (un-normalized) space."""
        dev = self.head.device
        ob = torch.as_tensor(self.obs_norm.normalize(obs_raw), dtype=torch.float32, device=dev)
        kw = {} if sampler == "auto" else {"sampler": sampler}
        a = self.head.sample(ob, nfe=nfe, **kw)
        return self.act_norm.unnormalize(a.cpu().numpy())

    def action_chunk_policy(self, nfe: int, sampler: str = "auto") -> Callable[[np.ndarray], np.ndarray]:
        """Wrap into a `policy(obs[B,do]) -> action[B,da]` for nav rollouts."""
        return lambda obs_raw: self.sample_actions(obs_raw, nfe=nfe, sampler=sampler)


def train_head(
    head: GenerativeHead,
    obs: np.ndarray,
    act: np.ndarray,
    cfg: TrainConfig,
    normalize_obs: bool = True,
) -> TrainedPolicy:
    dev = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    head = head.to(dev).train()

    obs_norm = Normalizer.fit(obs) if normalize_obs else Normalizer(
        lo=np.zeros(obs.shape[1], np.float32), hi=np.ones(obs.shape[1], np.float32)
    )
    act_norm = Normalizer.fit(act)
    O = torch.as_tensor(obs_norm.normalize(obs), dtype=torch.float32, device=dev)
    A = torch.as_tensor(act_norm.normalize(act), dtype=torch.float32, device=dev)
    n = O.shape[0]

    opt = torch.optim.AdamW(head.trainable_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = EMA(head, cfg.ema_decay) if cfg.use_ema else None
    g = torch.Generator(device="cpu").manual_seed(0)
    history = []

    for step in range(cfg.steps):
        idx = torch.randint(0, n, (cfg.batch_size,), generator=g).to(dev)
        for pg in opt.param_groups:
            pg["lr"] = cfg.lr * _lr_factor(step, cfg.steps, cfg.warmup)
        loss = head.loss(A[idx], O[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.trainable_parameters(), cfg.grad_clip)
        opt.step()
        head.on_train_step_end()
        if ema is not None:
            # warm up the EMA so short (smoke) runs still produce usable eval weights
            d = min(cfg.ema_decay, (step + 1) / (step + 11))
            ema.update(head, decay=d)
        if cfg.log_every and (step % cfg.log_every == 0 or step == cfg.steps - 1):
            history.append((step, float(loss.item())))

    if ema is not None:
        ema.copy_to(head)
    head.eval()
    return TrainedPolicy(head=head, obs_norm=obs_norm, act_norm=act_norm,
                         family=head.family, history=history)
