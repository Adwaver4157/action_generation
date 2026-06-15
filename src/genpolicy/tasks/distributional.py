"""Synthetic conditional-distribution tasks p(a | o), a in R^2.

These are *controllable* stand-ins for the policy phenomena the talk argues about.
Each task is a conditional generation problem: given observation `o`, model the
action distribution `p(a|o)`.  Success of a *sample* is defined by a task-specific
validity test (is the action on the valid support?).  This lets one success-rate
definition feed the same rliable machinery as the closed-loop nav benchmark.

Three tasks, chosen to make the heads' weaknesses visible and to drive an honest
rank reversal:

  obstacle  : bimodal (go left OR right); the *average* lands in a forbidden
              dead-zone.  This is the "averaging collapse" hero illustration --
              an MSE head provably fails it.
  gaussians : K well-separated point modes on a circle.  Targets are points, so
              straight (rectified-flow) paths are ideal even at NFE=1.
  arc       : a *curved* 1-D manifold.  A straight one-step map cuts the chord and
              lands off-manifold, so extreme few-step flow degrades here while
              diffusion's curved trajectory (or more steps) helps -> rank reversal
              vs `gaussians`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class DistTask:
    name: str
    dim_obs: int
    dim_act: int = 2
    val_radius: float = 0.18  # an action is "valid" if within this of the support
    family: str = "dist"

    # ---- to be provided by factory ----
    _sampler: object = field(default=None, repr=False)

    def make_dataset(self, n: int, seed: int):
        rng = np.random.default_rng(seed)
        return self._sampler.sample(n, rng)

    def eval_obs(self, n: int, seed: int) -> np.ndarray:
        """A fixed set of conditioning observations for evaluation."""
        rng = np.random.default_rng(10_000 + seed)
        return self._sampler.eval_obs(n, rng)

    def success(self, obs: np.ndarray, act: np.ndarray) -> np.ndarray:
        """Per-sample boolean validity given the conditioning obs (same row order)."""
        return self._sampler.success(obs, act, self.val_radius)

    def modes(self, obs_row: np.ndarray) -> np.ndarray:
        """Ground-truth modes (K, 2) for a single observation (for viz/coverage)."""
        return self._sampler.modes(obs_row)

    def deadzone(self, obs_row: np.ndarray):
        """(center, radius) of a forbidden 'averaged' region, or None."""
        return self._sampler.deadzone(obs_row)


# --------------------------------------------------------------------------- #
class _Obstacle:
    """Bimodal: action is a 2-D heading that goes left or right of an obstacle.

    obs = [gap_y] in [-0.3, 0.3] shifts the modes vertically; modes sit at
    (+x, +y) and (+x, -y).  The straight-ahead average (x, gap_y) is forbidden.
    """

    K = 2

    def _mode_centers(self, gap_y):
        gap_y = np.asarray(gap_y).reshape(-1)
        up = np.stack([np.full_like(gap_y, 0.55), gap_y + 0.55], axis=-1)
        dn = np.stack([np.full_like(gap_y, 0.55), gap_y - 0.55], axis=-1)
        return up, dn  # each (N,2)

    def sample(self, n, rng):
        gap_y = rng.uniform(-0.3, 0.3, size=(n, 1)).astype(np.float32)
        up, dn = self._mode_centers(gap_y[:, 0])
        pick_up = rng.random(n) < 0.5
        ctr = np.where(pick_up[:, None], up, dn)
        act = (ctr + rng.normal(0, 0.06, size=(n, 2))).astype(np.float32)
        return gap_y, act

    def eval_obs(self, n, rng):
        return rng.uniform(-0.3, 0.3, size=(n, 1)).astype(np.float32)

    def success(self, obs, act, r):
        up, dn = self._mode_centers(obs[:, 0])
        d_up = np.linalg.norm(act - up, axis=-1)
        d_dn = np.linalg.norm(act - dn, axis=-1)
        near_mode = np.minimum(d_up, d_dn) <= r
        # `near_mode` already excludes the straight-ahead average (|mode-avg|=0.55 > r),
        # so the averaging-collapse claim holds on near_mode alone; the explicit
        # dead-zone below is a redundant safety margin (and is drawn in the viz).
        dz_c = np.stack([np.full(obs.shape[0], 0.55), obs[:, 0]], axis=-1)
        in_dead = np.linalg.norm(act - dz_c, axis=-1) <= 0.22
        return near_mode & (~in_dead)

    def modes(self, obs_row):
        up, dn = self._mode_centers(np.asarray(obs_row).reshape(1)[0])
        return np.stack([up[0], dn[0]], axis=0)

    def deadzone(self, obs_row):
        gap_y = float(np.asarray(obs_row).reshape(-1)[0])
        return np.array([0.55, gap_y], dtype=np.float32), 0.22


class _Gaussians:
    """K point-modes evenly placed on a circle; obs = rotation angle (1-D)."""

    def __init__(self, k=4, radius=0.8):
        self.K = k
        self.radius = radius

    def _centers(self, theta):
        theta = np.asarray(theta).reshape(-1, 1)  # (N,1)
        ks = np.arange(self.K)[None, :]  # (1,K)
        ang = theta + 2 * np.pi * ks / self.K  # (N,K)
        cx = self.radius * np.cos(ang)
        cy = self.radius * np.sin(ang)
        return np.stack([cx, cy], axis=-1)  # (N,K,2)

    def sample(self, n, rng):
        theta = rng.uniform(0, 2 * np.pi, size=(n, 1)).astype(np.float32)
        ctr = self._centers(theta[:, 0])  # (n,K,2)
        which = rng.integers(0, self.K, size=n)
        sel = ctr[np.arange(n), which]
        act = (sel + rng.normal(0, 0.05, size=(n, 2))).astype(np.float32)
        return theta, act

    def eval_obs(self, n, rng):
        return rng.uniform(0, 2 * np.pi, size=(n, 1)).astype(np.float32)

    def success(self, obs, act, r):
        ctr = self._centers(obs[:, 0])  # (N,K,2)
        d = np.linalg.norm(act[:, None, :] - ctr, axis=-1)  # (N,K)
        return d.min(axis=1) <= r

    def modes(self, obs_row):
        return self._centers(np.asarray(obs_row).reshape(1)[0])[0]

    def deadzone(self, obs_row):
        return None


class _Arc:
    """A *curved* 1-D manifold: action lies on an arc of a circle, parameterized
    by obs = phase s in [0,1].  Unimodal but curved -- a straight one-step map
    lands on the chord, off the arc.
    """

    K = 1

    def _point(self, s):
        s = np.asarray(s).reshape(-1)
        ang = np.pi * (0.15 + 0.7 * s)  # sweep ~126 deg of a circle
        return np.stack([0.8 * np.cos(ang), 0.8 * np.sin(ang) - 0.2], axis=-1)

    def sample(self, n, rng):
        s = rng.uniform(0, 1, size=(n, 1)).astype(np.float32)
        pt = self._point(s[:, 0])
        act = (pt + rng.normal(0, 0.04, size=(n, 2))).astype(np.float32)
        return s, act

    def eval_obs(self, n, rng):
        return rng.uniform(0, 1, size=(n, 1)).astype(np.float32)

    def success(self, obs, act, r):
        pt = self._point(obs[:, 0])
        return np.linalg.norm(act - pt, axis=-1) <= r

    def modes(self, obs_row):
        return self._point(np.asarray(obs_row).reshape(1)[0])[None, 0]

    def deadzone(self, obs_row):
        return None


_FACTORY = {
    "obstacle": lambda: DistTask("obstacle", dim_obs=1, val_radius=0.20, _sampler=_Obstacle()),
    "gaussians": lambda: DistTask("gaussians", dim_obs=1, val_radius=0.16, _sampler=_Gaussians(k=4)),
    "arc": lambda: DistTask("arc", dim_obs=1, val_radius=0.14, _sampler=_Arc()),
}


def make_dist_task(name: str) -> DistTask:
    if name not in _FACTORY:
        raise KeyError(f"unknown distributional task {name!r}; have {list(_FACTORY)}")
    return _FACTORY[name]()


DIST_TASKS = list(_FACTORY.keys())
