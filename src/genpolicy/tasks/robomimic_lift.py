"""Robomimic (robosuite/MuJoCo) Lift adapter -- a second *standard* simulator.

Same harness, new Task.  We read the official robomimic `low_dim` demonstrations
with plain h5py (no `robomimic` package needed -- it pulls an egl-probe build that
needs system GL headers), and roll out the real robosuite MuJoCo Lift task
closed-loop.  Low-dim object+proprio observation, OSC_POSE 7-D action.

BC observation (19-D, the robomimic low_dim convention):
    object(10) + robot0_eef_pos(3) + robot0_eef_quat(4) + robot0_gripper_qpos(2)
At rollout we rebuild the same 19-D vector from robosuite's obs dict.

VERSION FAITHFULNESS (diagnosed, then fixed): the demos (`*_v141.hdf5`) were
collected on robosuite 1.4.1.  On robosuite 1.5.x the *dynamics* stay faithful
(GT-action replay solves 10/10), but the *observation function* AND the flattened
*state-vector layout* changed, so:
  * train on the stored demo obs: the obs->action map is cleanly learnable
    (train normalized-MSE ~0.07), but at rollout the 1.5.x env emits a *different*
    obs than training -> covariate shift -> ~0 success.
  * `relabel_obs=True` (recompute obs by set_state+read on 1.5.x): set_state uses
    the new layout, so the cube lands at a different pose than the demo recorded
    -> obs inconsistent with the paired action -> not even learnable (MSE 0.85).

FIX: pin robosuite to the dataset's version (1.4.1, separate `.venv-sim14`,
py3.10) and reconstruct the rollout env *directly from the hdf5 `env_args`* (it
carries the full OSC_POSE controller config).  Then train-obs == eval-obs: with
1.4.1, recomputing the 19-D obs from the stored states reproduces the recorded
demo obs to max|diff| = 0.0 (vs ~0.007 on 1.5.x), and GT replay still solves
10/10.  `_get_env` branches on the installed robosuite version: <1.5 takes the
faithful env_args path; 1.5.x keeps the (off-distribution) composite-controller
path so the adapter still imports/runs there.
"""
from __future__ import annotations

import json
import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

# dataset obs keys (hdf5) and the matching robosuite-1.5 obs-dict keys
DATA_KEYS = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
ENV_KEYS = ["object-state", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
OBS_DIM = 19
ACT_DIM = 7


class RobomimicLiftTask:
    family = "sim"
    name = "lift"

    def __init__(self, hdf5_path: str, obs_horizon: int = 2, pred_horizon: int = 16,
                 action_horizon: int = 8, max_steps: int = 300, relabel_obs: bool = False):
        import h5py

        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.max_steps = max_steps
        # The robosuite *observation function* changed between the dataset's version
        # and the eval version, so the stored obs are off-distribution at rollout.
        # `relabel_obs` recomputes each demo's obs with the EVAL env's obs function
        # (set sim state -> read obs), making train-obs and eval-obs identical.
        self.relabel_obs = relabel_obs
        self._demos = []  # list of (obs[T,19], act[T,7], states[T,?])
        with h5py.File(hdf5_path, "r") as f:
            data = f["data"]
            # The exact env the demos were collected in (robosuite 1.4.1): name +
            # full OSC_POSE controller config.  Used to faithfully rebuild the
            # rollout env on 1.4.x so train-obs == eval-obs (see module docstring).
            self._env_args = json.loads(data.attrs["env_args"]) if "env_args" in data.attrs else None
            for name in data.keys():
                g = data[name]
                obs = np.concatenate([np.asarray(g["obs"][k], np.float32) for k in DATA_KEYS], axis=1)
                act = np.asarray(g["actions"], np.float32)
                states = np.asarray(g["states"], np.float32)
                self._demos.append((obs, act, states))
        self._env = None

    action_dim = ACT_DIM  # per-step action width (for the temporal conv backbone)

    @property
    def dim_obs(self) -> int:
        return OBS_DIM * self.obs_horizon

    @property
    def dim_act(self) -> int:
        return ACT_DIM * self.pred_horizon

    # ------------------------------------------------------------------ #
    def _obs_from_states(self, states: np.ndarray) -> np.ndarray:
        """Recompute the 19-D obs for each demo state using the EVAL env's obs fn."""
        env = self._get_env()
        env.reset()
        out = np.empty((len(states), OBS_DIM), np.float32)
        for i, s in enumerate(states):
            env.sim.set_state_from_flattened(s)
            env.sim.forward()
            out[i] = self._obs_vec(env._get_observations(force_update=True))
        return out

    def make_dataset(self, n_demos: int, seed: int):
        rng = np.random.default_rng(seed)
        demos = self._demos
        if n_demos and n_demos < len(demos):
            idx = rng.choice(len(demos), size=n_demos, replace=False)
            demos = [demos[i] for i in idx]
        oh, ph = self.obs_horizon, self.pred_horizon
        obs_list, act_list = [], []
        for obs, act, states in demos:
            if self.relabel_obs:
                obs = self._obs_from_states(states)
            T = len(obs)
            for t in range(T):
                hist = [obs[max(0, k)] for k in range(t - oh + 1, t + 1)]
                chunk = np.zeros((ph, ACT_DIM), np.float32)
                k = min(ph, T - t)
                chunk[:k] = act[t:t + k]
                if k < ph:
                    chunk[k:] = act[T - 1]
                obs_list.append(np.concatenate(hist).astype(np.float32))
                act_list.append(chunk.reshape(-1))
        return np.asarray(obs_list, np.float32), np.asarray(act_list, np.float32)

    # ------------------------------------------------------------------ #
    def _get_env(self):
        if self._env is None:
            import robosuite
            ver = tuple(int(x) for x in robosuite.__version__.split(".")[:2])
            if ver < (1, 5) and self._env_args is not None:
                # FAITHFUL path (robosuite 1.4.x): rebuild the *exact* env the demos
                # were collected in, straight from the hdf5 env_args (full OSC_POSE
                # controller config).  This makes train-obs == eval-obs.
                kw = dict(self._env_args["env_kwargs"])
                kw.update(has_renderer=False, has_offscreen_renderer=False,
                          use_camera_obs=False, horizon=self.max_steps)
                self._env = robosuite.make(self._env_args["env_name"], **kw)
            else:
                # robosuite 1.5.x fallback: composite-controller API.  The obs fn
                # differs from the 1.4.1 dataset, so BC is off-distribution here
                # (see module docstring); kept so the adapter still runs on 1.5.x.
                from robosuite.controllers import load_composite_controller_config
                cfg = load_composite_controller_config(controller="BASIC", robot="Panda")
                self._env = robosuite.make(
                    "Lift", robots="Panda", controller_configs=cfg,
                    has_renderer=False, has_offscreen_renderer=False,
                    use_camera_obs=False, use_object_obs=True,
                    reward_shaping=False, control_freq=20, horizon=self.max_steps,
                )
        return self._env

    def _obs_vec(self, obs_dict) -> np.ndarray:
        return np.concatenate([np.asarray(obs_dict[k], np.float32).ravel() for k in ENV_KEYS])

    def rollout(self, policy, seed: int) -> dict:
        from collections import deque

        env = self._get_env()
        np.random.seed(seed)  # robosuite init randomness
        obs = env.reset()
        v0 = self._obs_vec(obs)
        hist = deque([v0] * self.obs_horizon, maxlen=self.obs_horizon)
        success = False
        steps = 0
        done = False
        while steps < self.max_steps and not done:
            obs_vec = np.concatenate(list(hist))[None, :].astype(np.float32)
            chunk = policy(obs_vec)[0].reshape(self.pred_horizon, ACT_DIM)
            for j in range(self.action_horizon):
                a = np.clip(chunk[j], -1.0, 1.0).astype(np.float32)
                obs, r, env_done, info = env.step(a)  # robosuite: (obs, reward, done, info)
                steps += 1
                if env._check_success():
                    success = True
                hist.append(self._obs_vec(obs))
                if success or env_done:
                    done = True
                    break
            if steps >= self.max_steps:
                done = True
        return {"success": bool(success), "coverage": float(success)}


def make_lift_task(hdf5_path: str = "data/lift_ph_low_dim.hdf5", **kw) -> RobomimicLiftTask:
    if not os.path.exists(hdf5_path):
        raise FileNotFoundError(
            f"Lift demos not found at {hdf5_path}. Download with:\n"
            "  curl -L -o data/lift_ph_low_dim.hdf5 \\\n"
            "    http://downloads.cs.stanford.edu/downloads/rt_benchmark/lift/ph/low_dim_v141.hdf5")
    return RobomimicLiftTask(hdf5_path, **kw)
