"""Slide-ready figures (the four 勝負スライド + supporting plots).

Everything is driven by the results DataFrame (columns from eval.sweep_policy) plus,
for the multimodality figure, a dict of raw action samples collected at eval time.

Figure labels are kept in English to avoid missing-CJK-font "tofu"; the narrative
(in Japanese) lives in the README / results writeup.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import stats

# Consistent colors / order across every figure.
METHOD_STYLE = {
    "regression": dict(color="#888888", marker="x", label="regression (MSE)"),
    "diffusion-ddim": dict(color="#1f77b4", marker="o", label="diffusion (DDIM)"),
    "diffusion-ddpm": dict(color="#17becf", marker="s", label="diffusion (DDPM)"),
    "flow-euler": dict(color="#ff7f0e", marker="^", label="flow (Euler)"),
    "flow-heun": dict(color="#d62728", marker="v", label="flow (Heun)"),
    "meanflow": dict(color="#9467bd", marker="P", label="MeanFlow (few-step)"),
    "consistency": dict(color="#2ca02c", marker="D", label="consistency (few-step)"),
}
METHOD_ORDER = ["regression", "diffusion-ddim", "diffusion-ddpm", "flow-euler",
                "flow-heun", "meanflow", "consistency"]


def _style(m):
    return METHOD_STYLE.get(m, dict(color="black", marker=".", label=m))


def _methods_in(df, prefer=None):
    present = [m for m in METHOD_ORDER if m in set(df["method"])]
    if prefer:
        present = [m for m in present if m in prefer]
    return present


def _seed_matrix(df, method, tasks, value="success", nfe=None, sampler=None):
    """Build a (seeds, tasks) matrix of `value` for one method at a given NFE."""
    sub = df[df["method"] == method]
    if nfe is not None:
        sub = sub[sub["nfe_req"] == nfe]
    if sampler is not None:
        sub = sub[sub["sampler"] == sampler]
    if value not in sub.columns:
        value = "success"
    seeds = sorted(sub["seed"].unique())
    M = np.full((len(seeds), len(tasks)), np.nan)
    for i, s in enumerate(seeds):
        for j, t in enumerate(tasks):
            cell = sub[(sub["seed"] == s) & (sub["task"] == t)][value]
            if len(cell):
                M[i, j] = float(cell.mean())
    return M


# --------------------------------------------------------------------------- #
# Figure 1 -- Pareto: success vs NFE and success vs latency
# --------------------------------------------------------------------------- #
def fig_pareto(df: pd.DataFrame, tasks: List[str], path: str, title_suffix: str = "",
               metric: str = "success"):
    """Pareto of `metric` (default success; use 'coverage' for PushT, where strict
    is_success is sparse and coverage carries the signal) vs NFE and vs latency."""
    methods = _methods_in(df)
    if metric not in df.columns or df[metric].isna().all():
        metric = "success"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for m in methods:
        sub = df[df["method"] == m]
        # aggregate across seeds & tasks (IQM) at each requested NFE
        nfes = sorted(sub["nfe_req"].unique())
        xs, ys, los, his, lats = [], [], [], [], []
        for nfe in nfes:
            M = _seed_matrix(df, m, tasks, value=metric, nfe=nfe)
            if np.all(np.isnan(M)):
                continue
            pt, lo, hi = stats.stratified_bootstrap_ci(np.nan_to_num(M, nan=np.nanmean(M)), reps=1500)
            xs.append(nfe); ys.append(pt); los.append(lo); his.append(hi)
            lats.append(np.nanmedian(sub[sub["nfe_req"] == nfe]["latency_ms"]))
        if not xs:
            continue
        st = _style(m)
        axes[0].plot(xs, ys, "-", **{k: st[k] for k in ("color", "marker")}, label=st["label"], ms=7)
        axes[0].fill_between(xs, los, his, color=st["color"], alpha=0.15)
        order = np.argsort(lats)
        axes[1].plot(np.array(lats)[order], np.array(ys)[order], "-",
                     **{k: st[k] for k in ("color", "marker")}, label=st["label"], ms=7)

    for ax, xl in zip(axes, ["requested NFE (sampler steps / action)", "measured latency (ms / action, batch=1)"]):
        ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel(f"{metric} (IQM over seeds×tasks)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_title(f"{metric.capitalize()} vs compute budget (NFE)")
    axes[1].set_title(f"{metric.capitalize()} vs measured latency  (NFE ≠ latency)")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle(f"Pareto: {metric} vs inference budget{title_suffix}", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 2 -- Performance profiles + bootstrap CI (at matched NFE)
# --------------------------------------------------------------------------- #
def fig_perf_profile(df: pd.DataFrame, tasks: List[str], path: str, nfes=(1, 5)):
    methods = _methods_in(df)
    taus = np.linspace(0, 1, 41)
    fig, axes = plt.subplots(1, len(nfes), figsize=(6.4 * len(nfes), 5.2), squeeze=False)
    for k, nfe in enumerate(nfes):
        ax = axes[0][k]
        for m in methods:
            M = _seed_matrix(df, m, tasks, nfe=nfe)
            if np.all(np.isnan(M)):
                continue
            M = np.nan_to_num(M, nan=np.nanmean(M))
            pp = stats.performance_profile(M, taus, reps=800)
            st = _style(m)
            ax.plot(taus, pp["point"], color=st["color"], label=st["label"], lw=2)
            ax.fill_between(taus, pp["lo"], pp["hi"], color=st["color"], alpha=0.15)
        ax.set_xlabel("success threshold τ")
        ax.set_ylabel("fraction of runs with success > τ")
        ax.set_title(f"Performance profile @ NFE={nfe}")
        ax.set_ylim(-0.03, 1.03); ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(loc="lower left", fontsize=9)
    fig.suptitle("Performance profiles with stratified-bootstrap 95% CI", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 3 -- Rank-reversal table across benchmarks (at fixed low NFE)
# --------------------------------------------------------------------------- #
def fig_rank_reversal(df: pd.DataFrame, path: str, nfe: int = 5,
                      methods: Optional[List[str]] = None):
    methods = methods or ["diffusion-ddim", "flow-euler", "meanflow", "consistency"]
    methods = [m for m in methods if m in set(df["method"])]
    tasks = sorted(df["task"].unique(), key=lambda t: (df[df.task == t]["task_family"].iloc[0], t))
    # success per (task, method) at the chosen NFE (consistency uses min(nfe,4))
    succ = np.full((len(tasks), len(methods)), np.nan)
    for j, m in enumerate(methods):
        for i, t in enumerate(tasks):
            sub = df[(df.method == m) & (df.task == t)]
            avail = sorted(sub["nfe_req"].unique())
            use = nfe if nfe in avail else (max([a for a in avail if a <= nfe], default=min(avail)) if avail else None)
            if use is None:
                continue
            succ[i, j] = sub[sub.nfe_req == use]["success"].mean()
    ranks = np.argsort(np.argsort(-np.nan_to_num(succ, nan=-1), axis=1), axis=1) + 1  # 1 = best

    fig, ax = plt.subplots(figsize=(1.6 * len(methods) + 3, 0.7 * len(tasks) + 2))
    im = ax.imshow(ranks, cmap="RdYlGn_r", vmin=1, vmax=len(methods), aspect="auto")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([_style(m)["label"] for m in methods], rotation=20, ha="right")
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([f"{t}\n({df[df.task==t]['task_family'].iloc[0]})" for t in tasks])
    for i in range(len(tasks)):
        for j in range(len(methods)):
            if not np.isnan(succ[i, j]):
                ax.text(j, i, f"#{ranks[i,j]}\n{succ[i,j]:.2f}", ha="center", va="center",
                        fontsize=10, weight="bold")
    ax.set_title(f"Method ranking per benchmark @ NFE≈{nfe}\n(winner changes across rows ⇒ benchmark-dependent conclusions)",
                 fontsize=12, weight="bold")
    fig.colorbar(im, ax=ax, label="rank (1 = best)", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 4 -- Multimodality / mode collapse (needs raw samples)
# --------------------------------------------------------------------------- #
def fig_multimodality(samples: Dict[str, np.ndarray], modes: np.ndarray,
                      deadzone, path: str, obs_label: str = ""):
    """`samples[name]` = (S,2) sampled actions; `modes` = (K,2); deadzone=(center,r)."""
    names = [n for n in
             ["regression", "diffusion-ddim@50", "flow-euler@50", "flow-euler@1", "consistency@1"]
             if n in samples]
    if not names:
        names = list(samples.keys())
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.7), squeeze=False)
    for k, name in enumerate(names):
        ax = axes[0][k]
        S = samples[name]
        if deadzone is not None:
            c, r = deadzone
            ax.add_patch(plt.Circle(c, r, color="red", alpha=0.12))
            ax.add_patch(plt.Circle(c, r, color="red", fill=False, ls="--", lw=1.2))
        ax.scatter(S[:, 0], S[:, 1], s=6, alpha=0.35, color="#333333")
        ax.scatter(modes[:, 0], modes[:, 1], s=180, marker="*", color="gold",
                   edgecolor="black", zorder=5, label="true modes")
        cov = stats.mode_coverage(S, modes, radius=0.22)
        dz = stats.fraction_in_deadzone(S, deadzone[0], deadzone[1]) if deadzone is not None else 0.0
        ax.set_title(f"{name}\ncover={cov:.2f}  dead-zone={dz:.2f}", fontsize=10)
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
        lim = np.abs(modes).max() * 1.6 + 0.3
        ax.set_xlim(modes[:,0].mean()-lim, modes[:,0].mean()+lim)
        ax.set_ylim(-lim, lim)
    fig.suptitle(f"Action distribution at a fixed observation {obs_label}\n"
                 "MSE collapses to the (invalid) mean; few-step flow drops a mode",
                 fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 5 -- aggregate IQM + 95% CI (the canonical rliable bar plot)
# --------------------------------------------------------------------------- #
def fig_aggregate_ci(df: pd.DataFrame, tasks: List[str], path: str, nfe_pick: Optional[Dict[str, int]] = None):
    methods = _methods_in(df)
    nfe_pick = nfe_pick or {}
    rows = []
    for m in methods:
        sub = df[df.method == m]
        nfe = nfe_pick.get(m, sub["nfe_req"].max())  # default: best-effort (max NFE)
        if nfe not in set(sub["nfe_req"]):
            nfe = sub["nfe_req"].max()
        M = _seed_matrix(df, m, tasks, nfe=nfe)
        if np.all(np.isnan(M)):
            continue
        M = np.nan_to_num(M, nan=np.nanmean(M))
        pt, lo, hi = stats.stratified_bootstrap_ci(M, agg="iqm", reps=3000)
        rows.append((m, nfe, pt, lo, hi))
    fig, ax = plt.subplots(figsize=(1.4 * len(rows) + 3, 5))
    for i, (m, nfe, pt, lo, hi) in enumerate(rows):
        st = _style(m)
        ax.errorbar(i, pt, yerr=[[pt - lo], [hi - pt]], fmt=st["marker"], color=st["color"],
                    ms=12, capsize=6, lw=2)
        ax.text(i, hi + 0.02, f"NFE={nfe}", ha="center", fontsize=9)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([_style(m)["label"] for m, *_ in rows], rotation=20, ha="right")
    ax.set_ylabel("success IQM (over seeds×tasks)")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3, axis="y")
    ax.set_title("Aggregate performance with 95% stratified-bootstrap CI", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 6 -- nav trajectories (qualitative: routes + regression collapse)
# --------------------------------------------------------------------------- #
def fig_nav_rollouts(bench, rollouts: Dict[str, list], path: str):
    n = len(rollouts)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.8), squeeze=False)
    for k, (name, trajs) in enumerate(rollouts.items()):
        ax = axes[0][k]
        for (cx, cy, r) in bench.obstacles:
            ax.add_patch(plt.Circle((cx, cy), r, color="#cc4444", alpha=0.5))
        for tr in trajs:
            tr = np.asarray(tr)
            ax.plot(tr[:, 0], tr[:, 1], lw=1.0, alpha=0.6)
        ax.scatter(*bench.start, c="green", s=60, marker="o", zorder=5)
        ax.scatter(*bench.goal, c="blue", s=90, marker="*", zorder=5)
        ax.set_title(name, fontsize=11)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    fig.suptitle(f"Nav '{bench.name}': closed-loop rollouts", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path
