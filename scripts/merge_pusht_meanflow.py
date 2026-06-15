#!/usr/bin/env python
"""Merge the meanflow-only PushT run into the 4-head production CSV and re-render.

The meanflow run reused the conv_r30_s3 tag, so its rows live in the tagged file
while the 4-head data survived in the canonical CSV (the row-count guard kept it).
This concatenates them into a clean 5-head canonical CSV + a coverage Pareto.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from genpolicy import viz

CANON = "results/results_sim_pusht.csv"          # 4-head (regression/diffusion/flow/consistency)
TAGGED = "results/results_sim_pusht_conv_r30_s3.csv"  # meanflow-only after its run
OUT_CSV = "results/results_sim_pusht.csv"
OUT_TAGGED = "results/results_sim_pusht_conv_r30_s3_5head.csv"
FIG = "figures/fig_sim_pusht_pareto.png"

base = pd.read_csv(CANON)
extra = pd.read_csv(TAGGED)
mf = extra[extra["family"] == "meanflow"]
merged = pd.concat([base[base["family"] != "meanflow"], mf], ignore_index=True)
merged = merged.drop_duplicates(subset=["method", "sampler", "seed", "nfe_req"], keep="last")
merged.to_csv(OUT_CSV, index=False)
merged.to_csv(OUT_TAGGED, index=False)
print(f"merged -> {OUT_CSV}: methods={sorted(merged.method.unique())} rows={len(merged)} seeds={sorted(merged.seed.unique())}")

viz.fig_pareto(merged, ["pusht"], FIG, " (pusht, real sim)", metric="coverage")
print(f"rendered {FIG}")
piv = merged.groupby(["method", "nfe_req"]).coverage.mean().unstack().round(3)
print(piv.to_string())
