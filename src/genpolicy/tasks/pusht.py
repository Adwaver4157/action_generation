"""PushT adapter: a *standard* simulator benchmark plugged into the same harness.

This is the proof that the toy harness generalizes: nothing in `heads/`, `train.py`,
`eval.py`, `stats.py` or `viz.py` changes.  We only provide a new Task that
  (a) builds (obs, action-chunk) pairs from the official Diffusion Policy PushT
      demonstrations (zarr), and
  (b) rolls out the real `gym_pusht` environment closed-loop.

PushT is the canonical multimodal manipulation benchmark (push a T block onto a
target pose); success is the env's coverage-based `is_success`.  We use the
low-dim *state* observation (no rendering needed), with an observation history of
`obs_horizon` frames and a predicted action chunk of `pred_horizon`, executing
`action_horizon` before re-planning -- the standard Diffusion-Policy receding
horizon.
"""
from __future__ import annotations

import os
from collections import deque

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless pygame (WSL2-safe)

STATE_DIM = 5  # [agent_x, agent_y, block_x, block_y, block_angle]
ACT_DIM = 2    # target position in [0, 512]


class PushTTask:
    family = "sim"
    name = "pusht"

    def __init__(self, zarr_path: str, obs_horizon: int = 2, pred_horizon: int = 16,
                 action_horizon: int = 8, max_steps: int = 300):
        import zarr

        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.max_steps = max_steps
        z = zarr.open(zarr_path, mode="r")
        self._state = np.asarray(z["data/state"][:], np.float32)   # (N,5)
        self._action = np.asarray(z["data/action"][:], np.float32)  # (N,2)
        self._episode_ends = np.asarray(z["meta/episode_ends"][:], np.int64)
        self._env = None

    action_dim = ACT_DIM  # per-step action width (for the temporal conv backbone)

    @property
    def dim_obs(self) -> int:
        return STATE_DIM * self.obs_horizon

    @property
    def dim_act(self) -> int:
        return ACT_DIM * self.pred_horizon

    # ------------------------------------------------------------------ #
    def _episodes(self):
        starts = np.concatenate([[0], self._episode_ends[:-1]])
        return list(zip(starts, self._episode_ends))

    def make_dataset(self, n_demos: int, seed: int):
        """(obs, action-chunk) pairs from the demos. `n_demos` caps the #episodes used."""
        eps = self._episodes()
        rng = np.random.default_rng(seed)
        if n_demos and n_demos < len(eps):
            idx = rng.choice(len(eps), size=n_demos, replace=False)
            eps = [eps[i] for i in idx]
        obs_list, act_list = [], []
        oh, ph = self.obs_horizon, self.pred_horizon
        for s, e in eps:
            states = self._state[s:e]
            actions = self._action[s:e]
            T = len(states)
            for t in range(T):
                # observation history: last `oh` states (pad with the first state)
                lo = t - oh + 1
                hist = [states[max(0, k)] for k in range(lo, t + 1)]
                obs = np.concatenate(hist).astype(np.float32)
                # action chunk: next `ph` actions (pad by repeating the last)
                chunk = np.zeros((ph, ACT_DIM), np.float32)
                k = min(ph, T - t)
                chunk[:k] = actions[t:t + k]
                if k < ph:
                    chunk[k:] = actions[T - 1]
                obs_list.append(obs)
                act_list.append(chunk.reshape(-1))
        return np.asarray(obs_list, np.float32), np.asarray(act_list, np.float32)

    # ------------------------------------------------------------------ #
    def _get_env(self):
        if self._env is None:
            import gym_pusht  # noqa: F401  (registers the env)
            import gymnasium as gym
            self._env = gym.make("gym_pusht/PushT-v0", obs_type="state",
                                 max_episode_steps=self.max_steps)
        return self._env

    def rollout(self, policy, seed: int) -> dict:
        """One closed-loop episode in the real PushT sim. `policy(obs[1,do])->chunk[1,da]`."""
        env = self._get_env()
        obs, info = env.reset(seed=seed)
        hist = deque([np.asarray(obs, np.float32)] * self.obs_horizon, maxlen=self.obs_horizon)
        success = False
        max_cov = 0.0
        steps = 0
        done = False
        while steps < self.max_steps and not done:
            obs_vec = np.concatenate(list(hist))[None, :].astype(np.float32)
            chunk = policy(obs_vec)[0].reshape(self.pred_horizon, ACT_DIM)
            for j in range(self.action_horizon):
                a = np.clip(chunk[j], 0.0, 512.0).astype(np.float32)
                obs, r, term, trunc, info = env.step(a)
                hist.append(np.asarray(obs, np.float32))
                steps += 1
                max_cov = max(max_cov, float(info.get("coverage", 0.0)))
                if float(info.get("is_success", 0.0)) > 0.5:
                    success = True
                if term or trunc or success:
                    done = True
                    break
        return {"success": bool(success), "coverage": float(max_cov)}


def make_pusht_task(zarr_path: str = "data/pusht/pusht_cchi_v7_replay.zarr", **kw) -> PushTTask:
    if not os.path.exists(zarr_path):
        raise FileNotFoundError(
            f"PushT demos not found at {zarr_path}. Download with:\n"
            "  curl -L -o data/pusht.zip https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip\n"
            "  python -c \"import zipfile; zipfile.ZipFile('data/pusht.zip').extractall('data/')\"")
    return PushTTask(zarr_path, **kw)
