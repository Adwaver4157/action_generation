#!/usr/bin/env python
"""Run the controlled comparison on a STANDARD simulator (PushT / Robomimic Lift).

Same heads / eval / stats / viz as the toy harness -- only the Task changes.

    python scripts/run_sim.py --bench pusht --steps 6000 --rollouts 20
    python scripts/run_sim.py --bench lift  --steps 3000 --rollouts 20

Outputs: results/results_sim_<bench>.csv and figures/fig_sim_<bench>_pareto.png
Note: real-env rollouts are sequential and dominate eval time -- keep --rollouts modest.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless pygame (PushT)
os.environ.setdefault("MUJOCO_GL", "egl")          # headless MuJoCo (robosuite)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from genpolicy import eval as ev
from genpolicy import viz
from genpolicy.heads import build_head
from genpolicy.train import TrainConfig, train_head
from genpolicy.utils import set_seed


ROBOMIMIC_BENCHES = ["lift", "can", "square", "tool_hang", "transport"]


def make_task(bench: str):
    if bench == "pusht":
        from genpolicy.tasks.pusht import make_pusht_task
        return make_pusht_task()
    if bench in ROBOMIMIC_BENCHES:
        from genpolicy.tasks.robomimic import make_robomimic_task
        return make_robomimic_task(bench)
    raise ValueError(f"unknown bench {bench!r} (use pusht|{'|'.join(ROBOMIMIC_BENCHES)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["pusht"] + ROBOMIMIC_BENCHES)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--heads", nargs="+",
                    default=["regression", "diffusion", "flow", "consistency"])
    ap.add_argument("--backbone", default="conv", choices=["mlp", "conv"],
                    help="conv = temporal 1D-conv (Diffusion-Policy style); recommended for sims")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    resdir = os.path.join(args.outdir, "results")
    figdir = os.path.join(args.outdir, "figures")
    os.makedirs(resdir, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)

    t0 = time.time()
    task = make_task(args.bench)
    head_kw = dict(hidden=256, n_blocks=4, backbone=args.backbone, action_dim=task.action_dim)
    print(f"[{args.bench}] dim_obs={task.dim_obs} dim_act={task.dim_act} "
          f"backbone={args.backbone} action_dim={task.action_dim}")
    records = []
    for seed in args.seeds:
        set_seed(seed)
        O, A = task.make_dataset(0, seed=seed)
        print(f"  seed={seed} dataset obs{O.shape} act{A.shape} ({time.time()-t0:.0f}s)")
        cfg = TrainConfig(steps=args.steps, device=args.device)
        cfg._seed = seed
        pols = {}
        for fam in [h for h in args.heads if h != "consistency"]:
            set_seed(seed)
            pols[fam] = train_head(build_head(fam, task.dim_act, task.dim_obs, **head_kw), O, A, cfg)
        if "consistency" in args.heads and "flow" in pols:
            set_seed(seed)
            ch = build_head("consistency", task.dim_act, task.dim_obs, **head_kw)
            ch.set_teacher(pols["flow"].head)
            pols["consistency"] = train_head(ch, O, A, cfg)
        print(f"  seed={seed} trained {list(pols)} ({time.time()-t0:.0f}s)")
        for fam, pol in pols.items():
            records += ev.sweep_policy(pol, task, seed=seed, n_rollouts=args.rollouts,
                                       latency_reps=20)
            print(f"    swept {fam} ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(records)
    # tag outputs by config so a small smoke (e.g. --rollouts 2 --heads flow) cannot
    # silently clobber a fuller production run (the overwrite bug a reviewer caught).
    tag = f"{args.backbone}_r{args.rollouts}_s{len(args.seeds)}"
    csv = os.path.join(resdir, f"results_sim_{args.bench}_{tag}.csv")
    df.to_csv(csv, index=False)
    # also refresh the canonical name ONLY if this run is at least as complete as
    # any existing one (>= rows), so the headline artifact always reflects the best run.
    canon = os.path.join(resdir, f"results_sim_{args.bench}.csv")
    if (not os.path.exists(canon)) or len(pd.read_csv(canon)) <= len(df):
        df.to_csv(canon, index=False)
    else:
        print(f"  (kept existing {canon}: it has more rows than this run)")
    print(f"\nsaved {csv} ({len(df)} rows)")
    # quick text summary
    has_cov = "coverage" in df.columns and df["coverage"].notna().any()
    rank_col = "coverage" if has_cov else "success"
    for m in sorted(df.method.unique()):
        sub = df[df.method == m]
        best = sub.loc[sub[rank_col].idxmax()]
        cov = f" coverage={best['coverage']:.3f}" if has_cov else ""
        print(f"  {m:16s} best success={best['success']:.3f}{cov} @nfe={int(best['nfe_req'])}")

    # PushT/Lift: strict is_success is sparse -> plot coverage (the real signal).
    metric = "coverage" if has_cov else "success"
    fig = viz.fig_pareto(df, [task.name], os.path.join(figdir, f"fig_sim_{args.bench}_{tag}.png"),
                         f" ({args.bench}, real sim)", metric=metric)
    canon_fig = os.path.join(figdir, f"fig_sim_{args.bench}_pareto.png")
    if (not os.path.exists(canon)) or len(pd.read_csv(canon)) <= len(df):
        viz.fig_pareto(df, [task.name], canon_fig, f" ({args.bench}, real sim)", metric=metric)
    print(f"saved {fig} (metric={metric})\nTOTAL {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
