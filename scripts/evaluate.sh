#!/usr/bin/env bash
# Evaluate a robomimic bench and ALWAYS ship BOTH deliverables:
#   (1) the success-rate grid (SR)  -> results/results_sim_<bench>.csv + fig_sim_<bench>_pareto.png
#   (2) a method-comparison video   -> figures/<bench>_videos/
# This is a hard project convention (see CLAUDE.md "Evaluation = SR + video, always").
#
#   bash scripts/evaluate.sh can                       # full grid (8000 steps, 25 rollouts) + video
#   bash scripts/evaluate.sh square --steps 3000 --rollouts 12   # lighter grid + video
set -euo pipefail
cd "$(dirname "$0")/.."
BENCH="${1:?usage: evaluate.sh <lift|can|square> [run_sim args...]}"; shift || true
PY=.venv-sim14/bin/python
[ -x "$PY" ] || { echo "missing $PY -- run: bash scripts/setup_lift14.sh"; exit 1; }

GRID_ARGS=("$@"); [ ${#GRID_ARGS[@]} -eq 0 ] && GRID_ARGS=(--steps 8000 --rollouts 25)

echo "== [1/2] success-rate grid (SR) =="
MUJOCO_GL=egl "$PY" scripts/run_sim.py --bench "$BENCH" --backbone conv "${GRID_ARGS[@]}"

echo "== [2/2] method-comparison video =="
bash scripts/render_comparison.sh "$BENCH"

echo "DONE: SR -> results/results_sim_${BENCH}.csv | video -> figures/${BENCH}_videos/"
