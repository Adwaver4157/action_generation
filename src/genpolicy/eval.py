"""Evaluation: NFE sweep, closed-loop success, sample validity, latency.

Success metric is unified to "fraction in [0,1]" so it feeds rliable directly:
  * nav  benchmarks -> closed-loop rollout success rate (reached goal, no collision)
  * dist tasks      -> fraction of sampled actions on the valid support

Latency is measured separately and consistently for every method: time a single
(batch=1) inference of `nfe` network evaluations, after warmup, median over reps.
NFE != latency (PLAN 2.5), so we report both.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from .train import TrainedPolicy

# Which (sampler, nfe-list) pairs to sweep per head family.
# Open-loop (dist) tasks get the full sweep -- NFE matters sharply there.
SWEEP: Dict[str, List[tuple]] = {
    "regression": [("auto", [1])],
    "diffusion": [("ddim", [1, 2, 5, 10, 50, 100]), ("ddpm", [2, 5, 10, 50, 100])],
    "flow": [("euler", [1, 2, 5, 10, 50, 100]), ("heun", [10, 50])],
    "meanflow": [("auto", [1, 2, 4])],
    "consistency": [("auto", [1, 2, 4])],
}

# Closed-loop (nav) tasks are forgiving, so a leaner grid keeps rollout cost down
# while still drawing the Pareto curve.
NAV_SWEEP: Dict[str, List[tuple]] = {
    "regression": [("auto", [1])],
    "diffusion": [("ddim", [1, 2, 5, 10, 50])],
    "flow": [("euler", [1, 2, 5, 10, 50])],
    "meanflow": [("auto", [1, 2, 4])],
    "consistency": [("auto", [1, 2, 4])],
}


def method_label(family: str, sampler: str) -> str:
    if sampler in ("auto", ""):
        return family
    return f"{family}-{sampler}"


# --------------------------------------------------------------------------- #
def nav_success(policy: TrainedPolicy, bench, nfe: int, sampler: str,
                n_rollouts: int, seed: int) -> Dict[str, float]:
    starts = bench.eval_starts(n_rollouts, seed)
    fn = policy.action_chunk_policy(nfe=nfe, sampler=sampler)
    r = bench.rollout_batch(fn, starts)  # vectorized: one batched policy call per re-plan
    return {"success": float(r["success"].mean()),
            "collision": float(r["collided"].mean()), "n": int(n_rollouts)}


def sim_success(policy: TrainedPolicy, task, nfe: int, sampler: str,
                n_rollouts: int, seed: int) -> Dict[str, float]:
    """Closed-loop rollouts in a real simulator (e.g. PushT). Sequential (real env)."""
    fn = policy.action_chunk_policy(nfe=nfe, sampler=sampler)
    succ, cov = [], []
    for i in range(n_rollouts):
        r = task.rollout(fn, seed=seed * 1000 + i)
        succ.append(r["success"])
        cov.append(r.get("coverage", float("nan")))
    return {"success": float(np.mean(succ)), "collision": float("nan"),
            "coverage": float(np.nanmean(cov)), "n": int(n_rollouts)}


def dist_metrics(policy: TrainedPolicy, task, nfe: int, sampler: str,
                 n_eval: int, seed: int) -> Dict[str, float]:
    obs = task.eval_obs(n_eval, seed)
    act = policy.sample_actions(obs, nfe=nfe, sampler=sampler)
    valid = task.success(obs, act)
    return {"success": float(valid.mean()), "collision": float("nan"), "n": int(n_eval)}


@torch.no_grad()
def measure_latency(policy: TrainedPolicy, dim_obs: int, nfe: int, sampler: str,
                    reps: int = 30, warmup: int = 5) -> float:
    """Median wall-clock (ms) of a single batch=1 inference of `nfe` net evals."""
    dev = policy.head.device
    cond = torch.zeros(1, dim_obs, device=dev)
    kw = {} if sampler == "auto" else {"sampler": sampler}
    for _ in range(warmup):
        policy.head.sample(cond, nfe=nfe, **kw)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        policy.head.sample(cond, nfe=nfe, **kw)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


# --------------------------------------------------------------------------- #
def sweep_policy(
    policy: TrainedPolicy,
    task,
    seed: int,
    n_rollouts: int = 50,
    n_eval: int = 4000,
    latency_reps: int = 30,
    sweep: Optional[Dict[str, List[tuple]]] = None,
) -> List[dict]:
    """Run the full NFE sweep for one trained policy on one task; return records."""
    sweep = sweep or (NAV_SWEEP if task.family in ("nav", "sim") else SWEEP)
    family = policy.family
    records = []
    for sampler, nfe_list in sweep.get(family, [("auto", [1])]):
        for nfe in nfe_list:
            if task.family == "nav":
                m = nav_success(policy, task, nfe, sampler, n_rollouts, seed)
            elif task.family == "sim":
                m = sim_success(policy, task, nfe, sampler, n_rollouts, seed)
            else:
                m = dist_metrics(policy, task, nfe, sampler, n_eval, seed)
            lat = measure_latency(policy, task.dim_obs, nfe, sampler, reps=latency_reps)
            records.append({
                "family": family,
                "method": method_label(family, sampler),
                "sampler": sampler,
                "task": task.name,
                "task_family": task.family,
                "seed": seed,
                "nfe_req": nfe,
                "nfe_actual": policy.head.actual_nfe(nfe, sampler),
                "success": m["success"],
                "collision": m["collision"],
                "coverage": m.get("coverage", float("nan")),
                "latency_ms": lat,
                "n_eval": m["n"],
            })
    return records
