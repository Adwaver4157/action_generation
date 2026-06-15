#!/usr/bin/env python
"""Train ONE head on PushT (conv) and render the SAME seeds to frames on disk.

Used by the method-comparison workflow: 4 of these run in parallel (one per head),
each saving frames for the same seed set, so a fair same-seed grid can be composed.

    python scripts/render_one_method.py --head flow --base 2000 --episodes 10
Saves: <outdir>/<head>/seed<k>.npz (frames,uint8 + success + coverage) and summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from PIL import Image

from genpolicy.heads import build_head
from genpolicy.tasks.pusht import ACT_DIM, make_pusht_task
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


def render_rollout(policy_fn, task, seed, size, every, max_steps=300):
    import gym_pusht  # noqa: F401
    import gymnasium as gym
    env = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array",
                   max_episode_steps=max_steps)
    obs, info = env.reset(seed=seed)
    hist = deque([np.asarray(obs, np.float32)] * task.obs_horizon, maxlen=task.obs_horizon)
    frames, success, max_cov, steps, done = [], False, 0.0, 0, False
    while steps < max_steps and not done:
        chunk = policy_fn(np.concatenate(list(hist))[None, :].astype(np.float32))[0].reshape(task.pred_horizon, ACT_DIM)
        for j in range(task.action_horizon):
            obs, r, term, trunc, info = env.step(np.clip(chunk[j], 0, 512).astype(np.float32))
            hist.append(np.asarray(obs, np.float32))
            steps += 1
            max_cov = max(max_cov, float(info.get("coverage", 0.0)))
            success = success or float(info.get("is_success", 0.0)) > 0.5
            if steps % every == 0:
                frames.append(np.asarray(Image.fromarray(env.render()).resize((size, size))))
            if term or trunc or success:
                done = True
                break
    env.close()
    return np.asarray(frames, np.uint8), success, max_cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--base", type=int, default=2000)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--size", type=int, default=180)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--outdir", default="data/render")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    d = os.path.join(args.outdir, args.head)
    os.makedirs(d, exist_ok=True)

    task = make_pusht_task()
    O, A = task.make_dataset(0, seed=0)
    pol = train_policy(args.head, task, O, A, args.steps, args.device)
    samp = {"diffusion": "ddim", "flow": "euler"}.get(args.head, "auto")
    nfe = args.nfe if args.head in ("diffusion", "flow") else (2 if args.head == "consistency" else 1)
    fn = pol.action_chunk_policy(nfe=nfe, sampler=samp)

    summary = []
    for k in range(args.episodes):
        seed = args.base + k
        frames, success, cov = render_rollout(fn, task, seed, args.size, args.every)
        np.savez_compressed(os.path.join(d, f"seed{k}.npz"), frames=frames,
                            success=success, coverage=cov)
        summary.append({"seed": seed, "k": k, "success": bool(success),
                        "coverage": round(cov, 3), "n_frames": int(len(frames))})
        print(f"[{args.head}] ep{k} seed={seed} success={success} cov={cov:.2f}")
    json.dump({"head": args.head, "nfe": nfe, "episodes": summary},
              open(os.path.join(d, "summary.json"), "w"), indent=2)
    sr = np.mean([s["success"] for s in summary])
    mc = np.mean([s["coverage"] for s in summary])
    print(f"[{args.head}] DONE success_rate={sr:.2f} mean_cov={mc:.3f}")


if __name__ == "__main__":
    main()
