#!/usr/bin/env python
"""Train ONE head on Robomimic Lift (robosuite 1.4.1) and render the SAME seeds.

The Lift twin of render_one_method.py.  MUST run in the pinned 1.4.1 env
(.venv-sim14) so train-obs == eval-obs (see SIMULATORS.md).  4 of these run in
parallel (one per head), each rendering the same seed set at the SAME NFE budget,
so compose_comparison.py can build a fair same-seed grid + side-by-side GIFs.

    MUJOCO_GL=egl .venv-sim14/bin/python scripts/render_one_method_lift.py --head flow --episodes 6

Renders at a LOW NFE budget by default (--nfe 1): that is the regime where the
methods diverge -- diffusion (DDIM, 1 step) drops the cube while flow / consistency
/ regression still grasp.  Saves data/render_lift/<head>/seed<k>.npz (frames,uint8
+ success + coverage) and summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from PIL import Image

from genpolicy.heads import build_head
from genpolicy.tasks.robomimic import make_robomimic_task
from genpolicy.train import TrainConfig, train_head
from genpolicy.utils import set_seed


def train_policy(head_name, task, O, A, steps, device):
    set_seed(0)
    kw = dict(backbone="conv", action_dim=task.action_dim, hidden=256, n_blocks=4)
    if head_name == "consistency":
        flow = train_head(build_head("flow", task.dim_act, task.dim_obs, **kw), O, A,
                          TrainConfig(steps=steps, device=device))
        set_seed(0)
        ch = build_head("consistency", task.dim_act, task.dim_obs, **kw)
        ch.set_teacher(flow.head)
        return train_head(ch, O, A, TrainConfig(steps=steps, device=device))
    return train_head(build_head(head_name, task.dim_act, task.dim_obs, **kw), O, A,
                      TrainConfig(steps=steps, device=device))


def make_render_env(task, max_steps):
    """A Lift env identical to the eval env but with the offscreen renderer ON."""
    import robosuite
    ea = task._env_args
    kw = dict(ea["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=True,
              use_camera_obs=False, horizon=max_steps)
    return robosuite.make(ea["env_name"], **kw)


def render_rollout(policy_fn, task, env, seed, size, every, camera, max_steps):
    np.random.seed(seed)
    obs = env.reset()
    hist = deque([task._obs_vec(obs)] * task.obs_horizon, maxlen=task.obs_horizon)
    frames, success, steps, done = [], False, 0, False

    def grab():
        im = env.sim.render(width=size, height=size, camera_name=camera)[::-1]  # egl frame is flipped
        frames.append(np.asarray(im, np.uint8))

    grab()
    while steps < max_steps and not done:
        obs_vec = np.concatenate(list(hist))[None, :].astype(np.float32)
        chunk = policy_fn(obs_vec)[0].reshape(task.pred_horizon, task.action_dim)
        for j in range(task.action_horizon):
            obs, r, env_done, info = env.step(np.clip(chunk[j], -1.0, 1.0).astype(np.float32))
            steps += 1
            if env._check_success():
                success = True
            hist.append(task._obs_vec(obs))
            if steps % every == 0:
                grab()
            if success or env_done:
                done = True
                break
    grab()
    # Lift's reward is binary grasp success; coverage mirrors it for the shared format.
    return np.asarray(frames, np.uint8), success, float(success)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--bench", default="lift")
    ap.add_argument("--base", type=int, default=3000)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--nfe", type=int, default=1)
    ap.add_argument("--size", type=int, default=240)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--camera", default="agentview")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--outdir", default=None, help="default: data/render_<bench>")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.outdir = args.outdir or f"data/render_{args.bench}"
    d = os.path.join(args.outdir, args.head)
    os.makedirs(d, exist_ok=True)

    task = make_robomimic_task(args.bench, max_steps=args.max_steps)
    O, A = task.make_dataset(0, seed=0)
    pol = train_policy(args.head, task, O, A, args.steps, args.device)
    samp = {"diffusion": "ddim", "flow": "euler"}.get(args.head, "auto")
    fn = pol.action_chunk_policy(nfe=args.nfe, sampler=samp)

    env = make_render_env(task, args.max_steps)
    summary = []
    for k in range(args.episodes):
        seed = args.base + k
        frames, success, cov = render_rollout(fn, task, env, seed, args.size,
                                               args.every, args.camera, args.max_steps)
        np.savez_compressed(os.path.join(d, f"seed{k}.npz"), frames=frames,
                            success=success, coverage=cov)
        summary.append({"seed": seed, "k": k, "success": bool(success),
                        "coverage": round(cov, 3), "n_frames": int(len(frames))})
        print(f"[{args.head}] ep{k} seed={seed} success={success} nf={len(frames)}")
    json.dump({"head": args.head, "nfe": args.nfe, "sampler": samp, "episodes": summary},
              open(os.path.join(d, "summary.json"), "w"), indent=2)
    sr = np.mean([s["success"] for s in summary])
    print(f"[{args.head}] DONE success_rate={sr:.2f} (nfe={args.nfe})")


if __name__ == "__main__":
    main()
