"""General Robomimic (robosuite/MuJoCo) adapter -- any single-arm `ph low_dim` task.

Same harness, one Task per benchmark.  We read the official robomimic `low_dim`
demos with plain h5py (no `robomimic` package), and roll out the real robosuite
MuJoCo task closed-loop.  Lift / Can (PickPlaceCan) / Square (NutAssemblySquare)
all share this code -- only the object-obs width and the env name differ, both
inferred from the hdf5.  OSC_POSE 7-D action, low-dim object+proprio obs.

VERSION FAITHFULNESS (see SIMULATORS.md): the `*_v141.hdf5` demos were collected
on robosuite 1.4.1.  On 1.5.x the obs function + flattened state layout changed,
so train-obs != eval-obs -> covariate shift -> ~0 success.  FIX: pin robosuite to
1.4.1 (`.venv-sim14`, py3.10) and rebuild the rollout env DIRECTLY from the hdf5
`env_args` (full OSC_POSE config).  On 1.4.x the recomputed obs matches the stored
demo obs to max|diff|=0.  `_get_env` branches on the installed robosuite version:
<1.5 -> the faithful env_args path; 1.5.x -> a composite-controller fallback so the
adapter still imports/runs (BC off-distribution there).
"""
from __future__ import annotations

import json
import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

# Canonical robomimic single/two-arm low_dim obs keys, in a fixed order.  We keep
# whichever are present in a given demo.  hdf5 key -> robosuite obs-dict key:
#   "object" lives under "object-state" in the env; the rest pass through.
LOWDIM_KEYS = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
               "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos"]
ENV_NAME_TO_BENCH = {"Lift": "lift", "PickPlaceCan": "can", "NutAssemblySquare": "square",
                     "ToolHang": "tool_hang", "TwoArmTransport": "transport"}


def _env_key(k: str) -> str:
    return "object-state" if k == "object" else k


class RobomimicTask:
    family = "sim"

    def __init__(self, hdf5_path: str, name: str | None = None, obs_horizon: int = 2,
                 pred_horizon: int = 16, action_horizon: int = 8, max_steps: int = 400,
                 relabel_obs: bool = False):
        import h5py

        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.max_steps = max_steps
        self.relabel_obs = relabel_obs
        self._demos = []  # list of (obs[T,OBS_DIM], act[T,ACT_DIM], states[T,?])
        with h5py.File(hdf5_path, "r") as f:
            data = f["data"]
            self._env_args = json.loads(data.attrs["env_args"]) if "env_args" in data.attrs else None
            names = list(data.keys())
            first = data[names[0]]
            # infer obs keys present + their concatenated width + the action width
            self.data_keys = [k for k in LOWDIM_KEYS if k in first["obs"]]
            self.env_keys = [_env_key(k) for k in self.data_keys]
            self.OBS_DIM = int(sum(first["obs"][k].shape[1] for k in self.data_keys))
            self.ACT_DIM = int(first["actions"].shape[1])
            for nm in names:
                g = data[nm]
                obs = np.concatenate([np.asarray(g["obs"][k], np.float32) for k in self.data_keys], axis=1)
                act = np.asarray(g["actions"], np.float32)
                states = np.asarray(g["states"], np.float32)
                self._demos.append((obs, act, states))
        env_name = (self._env_args or {}).get("env_name", "")
        self.name = name or ENV_NAME_TO_BENCH.get(env_name, env_name.lower() or "robomimic")
        self._env = None

    @property
    def action_dim(self) -> int:
        return self.ACT_DIM

    @property
    def dim_obs(self) -> int:
        return self.OBS_DIM * self.obs_horizon

    @property
    def dim_act(self) -> int:
        return self.ACT_DIM * self.pred_horizon

    # ------------------------------------------------------------------ #
    def _obs_from_states(self, states: np.ndarray) -> np.ndarray:
        env = self._get_env()
        env.reset()
        out = np.empty((len(states), self.OBS_DIM), np.float32)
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
        oh, ph, ad = self.obs_horizon, self.pred_horizon, self.ACT_DIM
        obs_list, act_list = [], []
        for obs, act, states in demos:
            if self.relabel_obs:
                obs = self._obs_from_states(states)
            T = len(obs)
            for t in range(T):
                hist = [obs[max(0, k)] for k in range(t - oh + 1, t + 1)]
                chunk = np.zeros((ph, ad), np.float32)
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
                # FAITHFUL path (robosuite 1.4.x): rebuild the exact env the demos
                # were collected in, straight from the hdf5 env_args.
                kw = dict(self._env_args["env_kwargs"])
                kw.update(has_renderer=False, has_offscreen_renderer=False,
                          use_camera_obs=False, horizon=self.max_steps)
                self._env = robosuite.make(self._env_args["env_name"], **kw)
            else:
                # robosuite 1.5.x fallback: composite-controller API (obs differs
                # from the 1.4.1 dataset, so BC is off-distribution here).
                from robosuite.controllers import load_composite_controller_config
                env_name = (self._env_args or {}).get("env_name", "Lift")
                cfg = load_composite_controller_config(controller="BASIC", robot="Panda")
                self._env = robosuite.make(
                    env_name, robots="Panda", controller_configs=cfg,
                    has_renderer=False, has_offscreen_renderer=False,
                    use_camera_obs=False, use_object_obs=True,
                    reward_shaping=False, control_freq=20, horizon=self.max_steps,
                )
        return self._env

    def _obs_vec(self, obs_dict) -> np.ndarray:
        return np.concatenate([np.asarray(obs_dict[k], np.float32).ravel() for k in self.env_keys])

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
            chunk = policy(obs_vec)[0].reshape(self.pred_horizon, self.ACT_DIM)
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


def make_robomimic_task(name: str = "lift", hdf5_path: str | None = None, **kw) -> RobomimicTask:
    hdf5_path = hdf5_path or f"data/{name}_ph_low_dim.hdf5"
    if not os.path.exists(hdf5_path):
        raise FileNotFoundError(
            f"Robomimic demos not found at {hdf5_path}. Download with e.g.:\n"
            f"  curl -L -o {hdf5_path} \\\n"
            f"    http://downloads.cs.stanford.edu/downloads/rt_benchmark/{name}/ph/low_dim_v141.hdf5")
    return RobomimicTask(hdf5_path, name=name, **kw)
