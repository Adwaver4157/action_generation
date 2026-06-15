#!/usr/bin/env python
"""Sweep MeanFlow knobs to improve the NFE=1 jump without hurting NFE>=2.

NFE=1 evaluates u(x0, 0, 1) -- the FULL-interval average velocity.  The default
logit-normal time sampling concentrates (s,e) in the interior, so the full
interval is under-trained, and the adaptive loss further downweights those hard
wide-interval samples.  This sweeps:
  * time_logit_std : 0.0 (uniform, wider intervals) vs 1.0 (logit-normal interior)
  * adaptive_p     : 0.0 / 0.25 / 0.5 (less downweighting of hard samples)
  * p_flow_ratio   : 0.5 / 0.75 / 0.9 (flow-matching anchoring)
on the NFE=1-weak toy benches.  Prints success @ NFE=1/2/4 per config.

    python scripts/tune_meanflow.py > /tmp/tune_meanflow.log
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from genpolicy.heads import build_head
from genpolicy.tasks.distributional import make_dist_task
from genpolicy.train import TrainConfig, train_head
from genpolicy.utils import set_seed

BENCHES = ["obstacle", "arc", "gaussians"]
NFES = [1, 2, 4]
STEPS = 4000
N_EVAL = 4000

CONFIGS = [
    dict(tag="baseline(default)", time_logit_std=1.0, adaptive_p=0.5, p_flow_ratio=0.75),
    dict(tag="uniform-time",      time_logit_std=0.0, adaptive_p=0.5, p_flow_ratio=0.75),
    dict(tag="uniform+ap.25",     time_logit_std=0.0, adaptive_p=0.25, p_flow_ratio=0.75),
    dict(tag="uniform+ap0",       time_logit_std=0.0, adaptive_p=0.0, p_flow_ratio=0.75),
    dict(tag="uniform+ap.25+pf.5", time_logit_std=0.0, adaptive_p=0.25, p_flow_ratio=0.5),
    dict(tag="uniform+ap.25+pf.9", time_logit_std=0.0, adaptive_p=0.25, p_flow_ratio=0.9),
    dict(tag="logit.6+ap.25",     time_logit_std=0.6, adaptive_p=0.25, p_flow_ratio=0.75),
]


def eval_success(pol, task, nfe, seed=0):
    obs = task.eval_obs(N_EVAL, seed)
    act = pol.sample_actions(obs, nfe=nfe, sampler="auto")
    return float(task.success(obs, act).mean())


def run_one(cfg, bench, seed=0):
    task = make_dist_task(bench)
    set_seed(seed)
    O, A = task.make_dataset(8000, seed=seed)
    head = build_head("meanflow", task.dim_act, task.dim_obs,
                      time_logit_std=cfg["time_logit_std"],
                      adaptive_p=cfg["adaptive_p"], p_flow_ratio=cfg["p_flow_ratio"])
    set_seed(seed)
    pol = train_head(head, O, A, TrainConfig(steps=STEPS, device="cuda"))
    return {n: eval_success(pol, task, n, seed) for n in NFES}


def main():
    rows = []
    for cfg in CONFIGS:
        res = {b: run_one(cfg, b) for b in BENCHES}
        rows.append((cfg["tag"], res))
        # incremental print
        line = f"{cfg['tag']:22s}"
        for b in BENCHES:
            line += f" | {b[:4]} " + " ".join(f"{res[b][n]:.2f}" for n in NFES)
        print(line, flush=True)
    print("\n(columns per bench: NFE=1 NFE=2 NFE=4)")
    # score = mean NFE=1 success across benches (the thing we want to lift)
    print("\nranked by mean NFE=1 success:")
    scored = sorted(rows, key=lambda r: -np.mean([r[1][b][1] for b in BENCHES]))
    for tag, res in scored:
        m1 = np.mean([res[b][1] for b in BENCHES])
        m2 = np.mean([res[b][2] for b in BENCHES])
        print(f"  {tag:22s} meanNFE1={m1:.3f}  meanNFE2={m2:.3f}")


if __name__ == "__main__":
    main()
