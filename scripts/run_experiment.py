#!/usr/bin/env python
"""End-to-end controlled comparison: train grid -> NFE sweep -> stats -> figures.

Usage:
    python scripts/run_experiment.py --preset smoke     # fast end-to-end check (~minutes)
    python scripts/run_experiment.py --preset light      # real figures, 3 seeds
    python scripts/run_experiment.py --preset full       # 5 seeds, all benchmarks

The design principle (PLAN 2): a *shared* backbone/observation/action; only the
generative head changes; every head trained under the *same* budget.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from genpolicy import eval as ev
from genpolicy import stats, viz
from genpolicy.heads import build_head
from genpolicy.tasks import make_dist_task, make_nav_benchmark
from genpolicy.train import TrainConfig, train_head
from genpolicy.utils import set_seed

PRESETS = {
    "smoke": dict(steps=400, seeds=[0, 1], dist_tasks=["obstacle", "gaussians"],
                  nav_tasks=["detour"], n_demos=600, n_rollouts=20, n_eval=2000, latency_reps=15),
    "light": dict(steps=2500, seeds=[0, 1, 2], dist_tasks=["obstacle", "gaussians", "arc"],
                  nav_tasks=["detour", "narrow", "slalom"], n_demos=1000, n_rollouts=40,
                  n_eval=4000, latency_reps=25),
    "full": dict(steps=6000, seeds=[0, 1, 2, 3, 4], dist_tasks=["obstacle", "gaussians", "arc"],
                 nav_tasks=["detour", "narrow", "slalom"], n_demos=1200, n_rollouts=50,
                 n_eval=6000, latency_reps=30),
}

HEAD_KW = dict(hidden=256, n_blocks=4)


def train_all_heads(task, data, cfg):
    """Train every head on one task/seed (flow before its consistency student).

    regression/diffusion/flow/meanflow are from-scratch; consistency distills flow.
    """
    O, A = data
    pols = {}
    for fam in ["regression", "diffusion", "flow", "meanflow"]:
        set_seed(cfg_seed_of(cfg))
        head = build_head(fam, task.dim_act, task.dim_obs, **HEAD_KW)
        pols[fam] = train_head(head, O, A, cfg)
    set_seed(cfg_seed_of(cfg))
    chead = build_head("consistency", task.dim_act, task.dim_obs, **HEAD_KW)
    chead.set_teacher(pols["flow"].head)
    pols["consistency"] = train_head(chead, O, A, cfg)
    return pols


# the seed is threaded via a closure on cfg to keep per-head init reproducible
def cfg_seed_of(cfg):
    return getattr(cfg, "_seed", 0)


def collect_multimodal(pols, task, n=1500):
    """Action samples at a fixed observation, for the mode-collapse figure."""
    obs_row = np.array([0.0], np.float32)
    obs = np.repeat(obs_row[None, :], n, axis=0)
    out = {}
    out["regression"] = pols["regression"].sample_actions(obs, nfe=1, sampler="auto")
    out["diffusion-ddim@50"] = pols["diffusion"].sample_actions(obs, nfe=50, sampler="ddim")
    out["flow-euler@50"] = pols["flow"].sample_actions(obs, nfe=50, sampler="euler")
    out["flow-euler@1"] = pols["flow"].sample_actions(obs, nfe=1, sampler="euler")
    out["consistency@1"] = pols["consistency"].sample_actions(obs, nfe=1, sampler="auto")
    return out, task.modes(obs_row), task.deadzone(obs_row)


def collect_nav_rollouts(pols, bench, n=15, seed=0):
    starts = bench.eval_starts(n, seed)
    specs = {"regression": (1, "auto"), "flow@1": (1, "euler"),
             "flow@50": (50, "euler"), "diffusion@10": (10, "ddim")}
    trajs = {}
    for name, (nfe, samp) in specs.items():
        fam = name.split("@")[0]
        pol = pols[fam]
        fn = pol.action_chunk_policy(nfe=nfe, sampler=samp)
        trajs[name] = [bench.rollout(fn, starts[i])["trajectory"] for i in range(n)]
    return trajs


def summarize(df: pd.DataFrame) -> dict:
    """Extract the key talk numbers from the results table."""
    s = {}
    # averaging collapse on obstacle
    if "obstacle" in set(df.task):
        ob = df[df.task == "obstacle"]
        reg = ob[ob.method == "regression"]["success"]
        s["obstacle_regression_success"] = float(reg.mean()) if len(reg) else None
        for m in ["diffusion-ddim", "flow-euler"]:
            mm = ob[ob.method == m]
            if len(mm):
                s[f"obstacle_{m}_best_success"] = float(mm["success"].max())
    # NFE at which flow / diffusion first reach 0.9 (aggregated over dist tasks)
    dist = df[df.task_family == "dist"]
    for m in ["flow-euler", "diffusion-ddim"]:
        mm = dist[dist.method == m].groupby("nfe_req")["success"].mean()
        reached = [int(n) for n, v in mm.items() if v >= 0.9]
        s[f"{m}_nfe_to_reach_0.9_dist"] = min(reached) if reached else None
    # few-step heads at NFE=1 (distilled consistency vs from-scratch meanflow)
    for m in ["consistency", "meanflow"]:
        cc = df[(df.method == m) & (df.nfe_req == 1)]["success"]
        s[f"{m}_nfe1_success"] = float(cc.mean()) if len(cc) else None
    # probability of improvement flow vs diffusion at low NFE (over dist tasks)
    for nfe in [2, 5]:
        tasks = sorted(dist.task.unique())
        Xf = _mat(dist, "flow-euler", tasks, nfe)
        Xd = _mat(dist, "diffusion-ddim", tasks, nfe)
        if Xf is not None and Xd is not None:
            p, lo, hi = stats.probability_of_improvement(Xf, Xd, reps=3000)
            s[f"P(flow>diffusion)@nfe{nfe}_dist"] = [round(p, 3), round(lo, 3), round(hi, 3)]
    # rank reversal: winner per benchmark at NFE~5
    winners = {}
    for t in sorted(df.task.unique()):
        sub = df[(df.task == t)]
        best = None
        for m in ["diffusion-ddim", "flow-euler", "consistency"]:
            mm = sub[sub.method == m]
            if not len(mm):
                continue
            avail = sorted(mm.nfe_req.unique())
            use = 5 if 5 in avail else max([a for a in avail if a <= 5] or [min(avail)])
            v = mm[mm.nfe_req == use]["success"].mean()
            if best is None or v > best[1]:
                best = (m, v)
        winners[t] = best[0] if best else None
    s["winner_per_benchmark@nfe5"] = winners
    return s


def _mat(df, method, tasks, nfe):
    seeds = sorted(df.seed.unique())
    M = np.full((len(seeds), len(tasks)), np.nan)
    sub = df[(df.method == method) & (df.nfe_req == nfe)]
    if not len(sub):
        return None
    for i, sd in enumerate(seeds):
        for j, t in enumerate(tasks):
            c = sub[(sub.seed == sd) & (sub.task == t)]["success"]
            if len(c):
                M[i, j] = float(c.mean())
    return np.nan_to_num(M, nan=np.nanmean(M))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smoke", choices=list(PRESETS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    P = dict(PRESETS[args.preset])
    if args.steps:
        P["steps"] = args.steps
    if args.seeds:
        P["seeds"] = args.seeds
    resdir = os.path.join(args.outdir, "results")
    figdir = os.path.join(args.outdir, "figures")
    os.makedirs(resdir, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)
    print(f"[preset={args.preset}] {P}")

    t0 = time.time()
    records = []
    multimodal = None
    nav_trajs = None

    all_tasks = [("dist", n) for n in P["dist_tasks"]] + [("nav", n) for n in P["nav_tasks"]]
    for kind, name in all_tasks:
        task = make_dist_task(name) if kind == "dist" else make_nav_benchmark(name)
        for seed in P["seeds"]:
            set_seed(seed)
            if kind == "dist":
                data = task.make_dataset(8000, seed=seed)
            else:
                data = task.make_dataset(P["n_demos"], seed=seed)
            cfg = TrainConfig(steps=P["steps"], device=args.device)
            cfg._seed = seed
            pols = train_all_heads(task, data, cfg)
            for fam, pol in pols.items():
                records += ev.sweep_policy(pol, task, seed=seed,
                                           n_rollouts=P["n_rollouts"], n_eval=P["n_eval"],
                                           latency_reps=P["latency_reps"])
            if name == "obstacle" and seed == P["seeds"][0]:
                multimodal = collect_multimodal(pols, task)
            if name == "detour" and seed == P["seeds"][0]:
                nav_trajs = (task, collect_nav_rollouts(pols, task, seed=seed))
            print(f"  done {kind}:{name} seed={seed}  ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(records)
    csv = os.path.join(resdir, "results.csv")
    df.to_csv(csv, index=False)
    print(f"\nsaved {csv}  ({len(df)} rows)")

    summ = summarize(df)
    with open(os.path.join(resdir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print("\n=== KEY NUMBERS ===")
    print(json.dumps(summ, indent=2))

    # ---- figures ----
    dist_tasks = P["dist_tasks"]
    nav_tasks = P["nav_tasks"]
    figs = []
    figs.append(viz.fig_pareto(df[df.task_family == "dist"], dist_tasks,
                               os.path.join(figdir, "fig1_pareto_dist.png"), " (open-loop dist tasks)"))
    if nav_tasks:
        figs.append(viz.fig_pareto(df[df.task_family == "nav"], nav_tasks,
                                   os.path.join(figdir, "fig1b_pareto_nav.png"), " (closed-loop nav)"))
    figs.append(viz.fig_perf_profile(df[df.task_family == "dist"], dist_tasks,
                                     os.path.join(figdir, "fig2_perf_profile.png"), nfes=(1, 5)))
    figs.append(viz.fig_rank_reversal(df, os.path.join(figdir, "fig3_rank_reversal.png"), nfe=5))
    if multimodal is not None:
        samples, modes, dz = multimodal
        figs.append(viz.fig_multimodality(samples, modes, dz,
                                          os.path.join(figdir, "fig4_multimodality.png"),
                                          obs_label="(obstacle, gap_y=0)"))
    figs.append(viz.fig_aggregate_ci(df[df.task_family == "dist"], dist_tasks,
                                     os.path.join(figdir, "fig5_aggregate_ci.png"),
                                     nfe_pick={"flow-euler": 5, "diffusion-ddim": 10,
                                               "consistency": 2, "meanflow": 2,
                                               "diffusion-ddpm": 10, "flow-heun": 10}))
    if nav_trajs is not None:
        nb, trajs = nav_trajs
        figs.append(viz.fig_nav_rollouts(nb, trajs, os.path.join(figdir, "fig6_nav_rollouts.png")))

    print("\nsaved figures:")
    for f in figs:
        print("  ", f)
    print(f"\nTOTAL {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
