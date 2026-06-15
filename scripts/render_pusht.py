#!/usr/bin/env python
"""Render PushT rollouts of a trained policy to GIFs (visualize the real-sim policy).

    python scripts/render_pusht.py --head flow --steps 8000 --episodes 8

Trains a (conv-backbone) policy on the PushT demos, rolls out the real gym_pusht
env with rgb_array rendering, and saves GIFs (the successful episodes + the best).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import deque

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless pygame
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from genpolicy.heads import build_head
from genpolicy.tasks.pusht import ACT_DIM, STATE_DIM, make_pusht_task
from genpolicy.train import TrainConfig, train_head
from genpolicy.utils import set_seed


def render_rollout(policy_fn, task, seed, size=320, every=3, max_steps=300):
    """Run one episode in a render-enabled env; return (frames, success, coverage)."""
    import gym_pusht  # noqa: F401
    import gymnasium as gym

    env = gym.make("gym_pusht/PushT-v0", obs_type="state",
                   render_mode="rgb_array", max_episode_steps=max_steps)
    obs, info = env.reset(seed=seed)
    hist = deque([np.asarray(obs, np.float32)] * task.obs_horizon, maxlen=task.obs_horizon)
    frames, success, max_cov, steps = [], False, 0.0, 0
    done = False
    while steps < max_steps and not done:
        chunk = policy_fn(np.concatenate(list(hist))[None, :].astype(np.float32))[0]
        chunk = chunk.reshape(task.pred_horizon, ACT_DIM)
        for j in range(task.action_horizon):
            a = np.clip(chunk[j], 0.0, 512.0).astype(np.float32)
            obs, r, term, trunc, info = env.step(a)
            hist.append(np.asarray(obs, np.float32))
            steps += 1
            max_cov = max(max_cov, float(info.get("coverage", 0.0)))
            if float(info.get("is_success", 0.0)) > 0.5:
                success = True
            if steps % every == 0:
                fr = Image.fromarray(env.render()).resize((size, size))
                frames.append(np.asarray(fr))
            if term or trunc or success:
                done = True
                break
    env.close()
    return frames, success, max_cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="flow", choices=["flow", "diffusion", "regression"])
    ap.add_argument("--backbone", default="conv", choices=["mlp", "conv"])
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--nfe", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--outdir", default="figures/pusht_videos")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    task = make_pusht_task()
    O, A = task.make_dataset(0, seed=0)
    set_seed(0)
    head = build_head(args.head, task.dim_act, task.dim_obs,
                      backbone=args.backbone, action_dim=task.action_dim, hidden=256, n_blocks=4)
    pol = train_head(head, O, A, TrainConfig(steps=args.steps, device=args.device))
    samp = "ddim" if args.head == "diffusion" else ("euler" if args.head == "flow" else "auto")
    fn = pol.action_chunk_policy(nfe=args.nfe, sampler=samp)
    print(f"trained {args.head}/{args.backbone}; rendering {args.episodes} episodes...")

    results = []
    for ep in range(args.episodes):
        frames, success, cov = render_rollout(fn, task, seed=1000 + ep)
        results.append((ep, success, cov, frames))
        print(f"  ep{ep}: success={success} coverage={cov:.2f} frames={len(frames)}")

    # save the successful episodes; always save the best-coverage one too
    results.sort(key=lambda r: (r[1], r[2]), reverse=True)
    saved = 0
    for ep, success, cov, frames in results:
        if (success or saved == 0) and frames:
            tag = "success" if success else f"cov{cov:.2f}"
            path = os.path.join(args.outdir, f"pusht_{args.head}_ep{ep}_{tag}.gif")
            imageio.mimsave(path, frames, duration=0.06, loop=0)
            print(f"  saved {path}  ({cov:.2f} coverage, {len(frames)} frames)")
            saved += 1
        if saved >= 3:
            break
    print(f"done: {saved} GIF(s) in {args.outdir}")


if __name__ == "__main__":
    main()
