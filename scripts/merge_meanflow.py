#!/usr/bin/env python
"""Merge a meanflow-only sim run into the base (4-head) canonical CSV + re-render.

The meanflow-only run reuses the conv_r25_s1 tag, so its rows live in the tagged
file while the 4-head data survives in the canonical CSV (the row-count guard kept
it).  This concatenates them into a clean 5-head canonical CSV + Pareto figure.
Same pattern as merge_pusht_meanflow.py, generalized to any sim bench.

    python scripts/merge_meanflow.py --bench lift --tag conv_r25_s1
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from genpolicy import viz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--tag", default="conv_r25_s1", help="tagged meanflow-only CSV suffix")
    args = ap.parse_args()

    canon = f"results/results_sim_{args.bench}.csv"
    tagged = f"results/results_sim_{args.bench}_{args.tag}.csv"
    fig = f"figures/fig_sim_{args.bench}_pareto.png"

    base = pd.read_csv(canon)
    extra = pd.read_csv(tagged)
    mf = extra[extra["family"] == "meanflow"]
    if mf.empty:
        print(f"no meanflow rows in {tagged}; nothing to merge")
        return
    merged = pd.concat([base[base["family"] != "meanflow"], mf], ignore_index=True)
    merged = merged.drop_duplicates(subset=["method", "sampler", "seed", "nfe_req"], keep="last")
    merged.to_csv(canon, index=False)
    # overwrite the tagged provenance file with the full merged grid (not meanflow-only)
    merged.to_csv(tagged, index=False)

    metric = "coverage" if merged["coverage"].notna().any() else "success"
    viz.fig_pareto(merged, [args.bench], fig, f" ({args.bench}, real sim)", metric=metric)
    print(f"merged -> {canon}: methods={sorted(merged.method.unique())} rows={len(merged)}")
    piv = merged.groupby(["method", "nfe_req"])[metric].mean().unstack().round(3)
    print(piv.to_string())


if __name__ == "__main__":
    main()
