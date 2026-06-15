#!/usr/bin/env python
"""Method x NFE performance matrix across all three benchmarks (slide asset).

One heatmap panel per benchmark -- rows = generative heads, cols = NFE budget,
cell = success/coverage (RdYlGn).  Reads only the committed result CSVs, so it
re-renders from the in-repo numbers with no training:

    python scripts/make_matrix.py            # -> figures/fig_matrix.png

The story it shows at a glance (PLAN's thesis): at LOW NFE flow >> diffusion,
they converge at HIGH NFE; the few-step heads (consistency / MeanFlow) sit at
NFE<=4; regression collapses on the multimodal toy but is fine on unimodal Lift.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# self-contained labels/order (no torch import) -- mirrors genpolicy.viz.METHOD_STYLE
ORDER = ["regression", "diffusion-ddim", "diffusion-ddpm", "flow-euler",
         "flow-heun", "meanflow", "consistency"]
LABEL = {"regression": "regression (MSE)", "diffusion-ddim": "diffusion (DDIM)",
         "diffusion-ddpm": "diffusion (DDPM)", "flow-euler": "flow (Euler)",
         "flow-heun": "flow (Heun)", "meanflow": "MeanFlow (few-step)",
         "consistency": "consistency (few-step)"}

PANELS = [
    dict(csv="results/results.csv", task="obstacle", metric="success",
         title="toy: obstacle (multimodal) — success"),
    dict(csv="results/results_sim_pusht.csv", task="pusht", metric="coverage",
         title="PushT (real sim, 3 seeds) — coverage"),
    dict(csv="results/results_sim_lift.csv", task="lift", metric="success",
         title="Robomimic Lift (real sim) — success"),
]


def panel(ax, cfg):
    df = pd.read_csv(cfg["csv"])
    if "task" in df.columns and cfg.get("task"):
        df = df[df["task"] == cfg["task"]]
    piv = df.pivot_table(index="method", columns="nfe_req", values=cfg["metric"])
    methods = [m for m in ORDER if m in piv.index]
    nfes = sorted(piv.columns)
    M = piv.loc[methods, nfes].values.astype(float)

    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(nfes)))
    ax.set_xticklabels([str(int(n)) for n in nfes])
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([LABEL.get(m, m) for m in methods])
    ax.set_xlabel("NFE (network evaluations)")
    ax.set_title(cfg["title"], fontsize=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = "–" if np.isnan(v) else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="#888" if np.isnan(v) else "black",
                    fontweight="normal" if np.isnan(v) else "bold")
    return im


def main():
    os.makedirs("figures", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4), constrained_layout=True)
    im = None
    for ax, cfg in zip(axes, PANELS):
        im = panel(ax, cfg)
        print(f"[{cfg['task']}] {cfg['metric']}: rendered")
    fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02, label="success / coverage")
    fig.get_layout_engine().set(w_pad=0.14, wspace=0.16)
    fig.suptitle("Method × NFE performance matrix  —  low NFE: flow ≫ diffusion  ·  "
                 "high NFE: converge  ·  few-step heads (consistency / MeanFlow) at NFE≤4",
                 fontsize=12.5)
    out = "figures/fig_matrix.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
