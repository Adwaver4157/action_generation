#!/usr/bin/env bash
# Build the pinned robosuite-1.4.1 env for FAITHFUL Robomimic Lift BC.
#
# Why a separate env: the Lift demos (`*_v141.hdf5`) were collected on robosuite
# 1.4.1.  On the main env's robosuite 1.5.x the observation function + 32-D state
# layout differ, so train-obs != eval-obs -> covariate shift -> 0 success.  Pinning
# robosuite to 1.4.1 makes recomputed obs match the stored demo obs to max|diff|=0
# (verified) and BC solves the task.  pixi's default feature pins python=3.12, which
# is incompatible with robosuite 1.4.1, so this is a standalone uv venv (py3.10).
#
#   bash scripts/setup_lift14.sh          # build .venv-sim14
#   bash scripts/run_lift14.sh            # run the Lift grid in it
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=.venv-sim14
uv venv --python 3.10 "$VENV"
PY="$VENV/bin/python"

# robosuite 1.4.1 was developed against mujoco 2.3.x and numpy<2; pin both.
uv pip install --python "$PY" \
  "numpy==1.26.4" scipy "mujoco==2.3.7" \
  opencv-python-headless termcolor pillow numba \
  h5py pandas "matplotlib<3.10" tqdm pyyaml imageio
# robosuite --no-deps to skip teleop deps (pynput->evdev needs kernel headers).
uv pip install --python "$PY" --no-deps "robosuite==1.4.1"
# Blackwell (RTX 50xx, sm_120) needs the cu128 torch wheel.
uv pip install --python "$PY" "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128

echo "== sanity =="
MUJOCO_GL=egl "$PY" -c "import robosuite,torch;print('robosuite',robosuite.__version__,'| torch',torch.__version__,'cuda',torch.cuda.is_available())"
echo "Built $VENV. Get demos if needed:  pixi run -e sim get-lift-data"
