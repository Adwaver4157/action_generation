#!/usr/bin/env bash
# Same-seed method-comparison VIDEO for a robomimic bench (lift/can/square).
# Renders 4 heads in parallel at a low NFE (the regime where methods diverge) and
# composes side-by-side GIFs + a grid into figures/<bench>_videos/.
#
# This is the VIDEO half of the project's "every evaluation ships SR + video" rule
# (see CLAUDE.md). Use scripts/evaluate.sh to do BOTH the SR grid and this in one go.
#
#   bash scripts/render_comparison.sh can          # NFE=1, 6 episodes
#   bash scripts/render_comparison.sh square 2 8   # NFE=2, 8 episodes
set -euo pipefail
cd "$(dirname "$0")/.."
BENCH="${1:?usage: render_comparison.sh <lift|can|square> [nfe] [episodes]}"
NFE="${2:-1}"; EPS="${3:-6}"
PY=.venv-sim14/bin/python
[ -x "$PY" ] || { echo "missing $PY -- run: bash scripts/setup_lift14.sh"; exit 1; }

for h in regression diffusion flow consistency; do
  MUJOCO_GL=egl "$PY" scripts/render_one_method_lift.py --bench "$BENCH" --head "$h" \
    --nfe "$NFE" --episodes "$EPS" > "/tmp/render_${BENCH}_${h}.log" 2>&1 &
done
wait
"$PY" scripts/compose_comparison.py --render-dir "data/render_${BENCH}" \
  --out "figures/${BENCH}_videos" --stride 2
echo "saved figures/${BENCH}_videos/  (compare_grid.png + compare_seed*.gif, NFE=${NFE})"
