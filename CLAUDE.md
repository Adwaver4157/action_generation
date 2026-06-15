# CLAUDE.md — genpolicy (LT: flow-matching vs diffusion policies)

Self-contained research harness for the LT talk **"flow-matching 方策は本当に diffusion より
強いのか"** (`PLAN.md`). It compares generative **action policies** under a *shared* harness —
only the generative head differs — across toy tasks and two standard sims (PushT, Robomimic Lift).
Thesis it demonstrates: at **low NFE flow ≫ diffusion**, they **converge at high NFE**, **NFE ≠ latency**,
and rankings **reverse by benchmark** — so "flow is stronger" is conditional, not absolute.

Communicate with the user in **Japanese**.

## How to run
```bash
# toy harness (pixi default env, py3.12 + torch cu128)
pixi run test                      # 20 unit tests
pixi run toy-light                 # reproduce the toy LT figures (light = ~2500 steps, 3 seeds)
python scripts/run_experiment.py --preset {smoke,light,full}

# PushT (pixi sim env: gym_pusht, no MuJoCo)
pixi run -e sim setup-robosuite && pixi run -e sim get-pusht-data
pixi run -e sim pusht              # conv backbone, 3-seed coverage grid

# Robomimic Lift — needs robosuite 1.4.1 in a SEPARATE env (see "Environments")
pixi run -e sim get-lift-data
bash scripts/setup_lift14.sh && bash scripts/run_lift14.sh

# slide assets (read committed CSVs only — no training)
python scripts/make_matrix.py      # figures/fig_matrix.png  (method × NFE heatmap, 3 benches)
# Lift comparison video: render 4 heads in parallel then compose (in .venv-sim14):
for h in regression diffusion flow consistency; do
  MUJOCO_GL=egl .venv-sim14/bin/python scripts/render_one_method_lift.py --head $h --episodes 6 & done; wait
python scripts/compose_comparison.py --render-dir data/render_lift --out figures/lift_videos
```

## Where results live (all committed except data/ & venvs)
- `results/results.csv` — toy grid (all benches/methods/seeds). `results/summary.json` — toy summary.
- `results/results_sim_pusht.csv` (+ `_conv_r30_s3` tagged) — PushT, 3-seed, metric = **coverage**.
- `results/results_sim_lift.csv` (+ `_conv_r25_s1` tagged) — Lift, metric = **success**.
- `figures/fig1..6*.png` — toy slide figures. `fig_sim_{pusht,lift}_pareto.png` — sim Pareto.
  `fig_matrix.png` — the method×NFE matrix. `figures/{pusht,lift}_videos/` — comparison GIFs + grid.
- Run outputs are **config-tagged** (`_{backbone}_r{rollouts}_s{seeds}`); the canonical un-tagged
  name is only refreshed when a run is ≥ as complete (row-count guard). This exists because a smoke
  run once clobbered a production artifact — never let that happen again.

## Environments (three)
1. **pixi default** — `pixi.toml`/`pixi.lock`, py3.12 + torch cu128 (RTX 5080, sm_120). Toy harness.
2. **pixi `sim` feature** — adds gym_pusht / pymunk<7 / zarr<3 / mujoco / robosuite **1.5.2**. PushT.
3. **`.venv-sim14`** (standalone uv venv, py3.10) — **robosuite 1.4.1** + mujoco 2.3.7 + numpy<2 + torch cu128.
   REQUIRED for faithful **Lift** BC: the demos are v1.4.1, and 1.5.x changed the obs function +
   32-D state layout (train-obs ≠ eval-obs → covariate shift → 0 success). pixi's default pins
   py3.12 which is incompatible with robosuite 1.4.1, hence a separate env. Build: `scripts/setup_lift14.sh`.

## Conventions & preferences (inferred from the user's requests)
- **Training light, pipeline first.** Keep training light; verify the full train→eval→stats→figure
  pipeline on a lightly-trained model before any heavy run. Default to small `--steps` / few rollouts
  to confirm plumbing, then scale only the axis that matters. (memory: keep-training-light-verify-pipeline)
- **Faithfulness before numbers.** For a new sim, verify the env is faithful (GT-action replay solves
  the task; recomputed obs match the stored demo obs to ~0) BEFORE trusting any BC result. The Lift
  success=0 bug was a version mismatch caught exactly this way.
- **Fairness is the whole point.** Every head shares steps / optimizer / EMA / capacity / task /
  eval budget — only `head.loss` differs. Don't tune one head harder than another.
- **Stats from scratch, verified.** rliable-style metrics (IQM via trim_mean, stratified bootstrap CI,
  perf profiles, P(improvement)) are reimplemented in `stats.py` and checked against the `rliable`
  package — keep them dependency-light and transparent.
- **Adversarially self-review** before claiming a result; report failures plainly (e.g. "全ヘッド0成功")
  with the diagnosis, not spin.
- **Git:** commit ONLY when the user explicitly asks; **never `git push` without asking**. Results CSVs
  and figures ARE committed (numbers live in-repo for reproducibility); `data/` and venvs are gitignored.
  Commit messages end with: `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.
- **Reproducible/declarative setup** (pixi) with pitfalls documented in `SIMULATORS.md`.

## Repo map
```
src/genpolicy/  nets.py (CondMLP / CondConv1D / make_backbone)
                heads/  base, regression, diffusion, flow, consistency, meanflow (+ build_head)
                tasks/  nav2d, distributional, pusht, robomimic_lift
                train.py  eval.py(NFE sweep+latency)  stats.py(rliable)  viz.py  utils.py(Normalizer/EMA)
scripts/        run_experiment.py(toy)  run_sim.py(pusht/lift)  setup_lift14.sh/run_lift14.sh
                make_matrix.py  render_one_method{,_lift}.py  compose_comparison.py  render_pusht.py
tests/test_harness.py   PLAN.md README.md SIMULATORS.md HANDOFF.md   figures/ results/
```

## Gotchas (this WSL2 env)
- PushT: `pymunk<7` (7 removed `add_collision_handler`), `zarr<3`, `SDL_VIDEODRIVER=dummy`.
- robosuite: install `--no-deps` (its teleop deps pynput→evdev need kernel headers). MuJoCo headless
  = `MUJOCO_GL=egl` (libEGL present). robosuite's offscreen EGL throws a harmless EGLError at exit.
- **Lift MUST run in `.venv-sim14` (robosuite 1.4.1)** — the pixi `sim` (1.5.x) path is off-distribution.
- When backgrounding a piped command, `grep` block-buffers to a file (no live progress); write the raw
  log and grep after, or avoid the pipe.
```
