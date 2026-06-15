#!/usr/bin/env python
"""Compose the method-comparison artifacts from per-method rendered frames.

After render_one_method{,_lift}.py has run for each head, this builds:
  * <out>/compare_seed<k>.gif  -- 4 methods side-by-side, same seed
  * <out>/compare_grid.png      -- rows=seeds, cols=methods, final frame
                                   + success/coverage (at-a-glance, all eps)

    python scripts/compose_comparison.py                                   # PushT (defaults)
    python scripts/compose_comparison.py --render-dir data/render_lift --out figures/lift_videos
"""
from __future__ import annotations

import argparse
import os
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

RENDER_DIR = "data/render"
OUT = "figures/pusht_videos"
GIF_STRIDE = 1   # subsample frames in the side-by-side GIF (keeps file size down)
METHODS = ["regression", "diffusion", "flow", "consistency"]
LABEL = {"regression": "regression (MSE)", "diffusion": "diffusion (DDIM)",
         "flow": "flow (Euler)", "consistency": "consistency (1-step)"}
GREEN, RED = (40, 170, 60), (210, 60, 60)


def load(method, k):
    p = os.path.join(RENDER_DIR, method, f"seed{k}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return dict(frames=z["frames"], success=bool(z["success"]), coverage=float(z["coverage"]))


def label_panel(img, method, success, cov, sz):
    """Frame -> labeled panel with a success/fail border + caption."""
    im = Image.fromarray(img).resize((sz, sz)).convert("RGB")
    border = GREEN if success else RED
    pad = Image.new("RGB", (sz + 8, sz + 30), border)
    pad.paste(im, (4, 4))
    d = ImageDraw.Draw(pad)
    d.text((6, sz + 8), f"{LABEL[method]}", fill="white")
    d.text((6, sz + 18), f"{'SUCCESS' if success else 'fail'}  cov={cov:.2f}", fill="white")
    return np.asarray(pad)


def n_episodes():
    d = os.path.join(RENDER_DIR, "flow")
    return len([f for f in os.listdir(d) if f.startswith("seed")]) if os.path.isdir(d) else 0


def make_seed_gif(k, sz=180):
    clips = {m: load(m, k) for m in METHODS}
    clips = {m: c for m, c in clips.items() if c is not None}
    if not clips:
        return None
    L = max(len(c["frames"]) for c in clips.values())
    out_frames = []
    for t in range(0, L, GIF_STRIDE):
        panels = []
        for m in METHODS:
            if m not in clips:
                continue
            fr = clips[m]["frames"]
            img = fr[min(t, len(fr) - 1)]
            panels.append(label_panel(img, m, clips[m]["success"], clips[m]["coverage"], sz))
        h = max(p.shape[0] for p in panels)
        panels = [np.pad(p, ((0, h - p.shape[0]), (0, 0), (0, 0)), constant_values=255) for p in panels]
        out_frames.append(np.concatenate(panels, axis=1))
    path = os.path.join(OUT, f"compare_seed{k}.gif")
    imageio.mimsave(path, out_frames, duration=0.07, loop=0)
    return path


def make_grid(n_eps, sz=120):
    rows = []
    header = [np.full((22, sz + 8, 3), 230, np.uint8)]  # corner
    for m in METHODS:
        h = Image.new("RGB", (sz + 8, 22), (60, 60, 60))
        ImageDraw.Draw(h).text((6, 6), LABEL[m], fill="white")
        header.append(np.asarray(h))
    rows.append(np.concatenate(header, axis=1))
    for k in range(n_eps):
        rlabel = Image.new("RGB", (sz + 8, sz + 30), (230, 230, 230))
        ImageDraw.Draw(rlabel).text((6, sz // 2), f"ep{k}", fill="black")
        row = [np.asarray(rlabel)]
        for m in METHODS:
            c = load(m, k)
            if c is None:
                row.append(np.full((sz + 30, sz + 8, 3), 200, np.uint8))
            else:
                row.append(label_panel(c["frames"][-1], m, c["success"], c["coverage"], sz))
        h = max(p.shape[0] for p in row)
        row = [np.pad(p, ((0, h - p.shape[0]), (0, 0), (0, 0)), constant_values=255) for p in row]
        rows.append(np.concatenate(row, axis=1))
    W = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    grid = np.concatenate(rows, axis=0)
    path = os.path.join(OUT, "compare_grid.png")
    Image.fromarray(grid).save(path)
    return path, grid


def main():
    global RENDER_DIR, OUT, GIF_STRIDE
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-dir", default=RENDER_DIR)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--stride", type=int, default=GIF_STRIDE,
                    help="subsample every Nth frame in the GIF to shrink file size")
    args = ap.parse_args()
    RENDER_DIR, OUT, GIF_STRIDE = args.render_dir, args.out, args.stride
    os.makedirs(OUT, exist_ok=True)
    n = n_episodes()
    print(f"composing comparison for {n} episodes x {len(METHODS)} methods")
    # success/coverage table
    print(f"{'method':14s} " + " ".join(f"ep{k}" for k in range(n)) + "  | succ_rate")
    for m in METHODS:
        cells, succ = [], []
        for k in range(n):
            c = load(m, k)
            if c is None:
                cells.append(" -- ")
            else:
                cells.append(("S" if c["success"] else ".") + f"{c['coverage']:.2f}")
                succ.append(c["success"])
        print(f"{m:14s} " + " ".join(cells) + f"  | {np.mean(succ) if succ else float('nan'):.2f}")
    gifs = [make_seed_gif(k) for k in range(n)]
    grid_path, _ = make_grid(n)
    print("saved GIFs:", [g for g in gifs if g])
    print("saved grid:", grid_path)


if __name__ == "__main__":
    main()
