#!/usr/bin/env bash
# Run the Robomimic Lift grid in the pinned robosuite-1.4.1 env (faithful BC).
# Build the env first with: bash scripts/setup_lift14.sh
#
#   bash scripts/run_lift14.sh                       # production grid (8000 steps, 25 rollouts)
#   bash scripts/run_lift14.sh --steps 3000 --rollouts 15 --heads regression   # quick check
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-sim14/bin/python
[ -x "$PY" ] || { echo "missing $PY -- run: bash scripts/setup_lift14.sh"; exit 1; }

if [ "$#" -eq 0 ]; then
  set -- --bench lift --backbone conv --steps 8000 --rollouts 25 \
         --heads regression diffusion flow consistency
else
  set -- --bench lift "$@"
fi
MUJOCO_GL=egl "$PY" scripts/run_sim.py "$@"
