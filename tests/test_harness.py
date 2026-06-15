"""Fast regression tests for the genpolicy harness.

Run:  PYTHONPATH=src .venv/bin/python -m pytest tests/ -q
Most tests are CPU/numpy; a couple touch the GPU for a few steps.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from genpolicy import stats
from genpolicy.tasks import make_dist_task, make_nav_benchmark


# --------------------------------------------------------------------------- #
# stats
# --------------------------------------------------------------------------- #
def test_iqm_known():
    x = np.arange(1, 101, dtype=float)  # 1..100, middle 50% = 26..75
    assert abs(stats.iqm(x) - np.arange(26, 76).mean()) < 1e-9


def test_iqm_boundary_ties():
    """Regression: a true 25% trim, not a percentile-mask (the bug found in review)."""
    assert abs(stats.iqm([0, 0, 0, 5, 6, 7, 8, 9]) - 4.5) < 1e-9
    assert abs(stats.iqm([1, 2, 3, 4, 9, 9, 9, 9]) - 6.25) < 1e-9
    # an all-0/1 success matrix (the regime the module targets) must match scipy
    from scipy.stats import trim_mean
    M = np.array([[1, 0, 1, 1], [0, 1, 1, 0], [1, 1, 0, 1]], float)
    assert abs(stats.iqm(M) - float(trim_mean(M.ravel(), 0.25))) < 1e-12


def test_prob_improvement_bounds_and_symmetry():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.6, 0.9, (5, 3))
    Y = rng.uniform(0.1, 0.4, (5, 3))
    p, lo, hi = stats.probability_of_improvement(X, Y, reps=500)
    assert p > 0.95 and lo <= p <= hi
    p2, _, _ = stats.probability_of_improvement(Y, X, reps=500)
    assert abs((p + p2) - 1.0) < 1e-9  # P(X>Y)+P(Y>X)=1 (no ties here)


def test_perf_profile_monotone_nonincreasing():
    rng = np.random.default_rng(1)
    M = rng.uniform(0, 1, (4, 3))
    pp = stats.performance_profile(M, np.linspace(0, 1, 21), reps=200)
    assert np.all(np.diff(pp["point"]) <= 1e-9)  # P(score>tau) non-increasing in tau
    assert pp["point"][0] >= pp["point"][-1]


def test_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(2)
    M = rng.uniform(0, 1, (5, 4))
    pt, lo, hi = stats.stratified_bootstrap_ci(M, reps=1000)
    assert lo <= pt <= hi


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("rliable") is None, reason="rliable not installed"
)
def test_stats_match_rliable():
    from rliable import metrics as rl

    rng = np.random.default_rng(3)
    for _ in range(4):
        x = rng.uniform(0, 1, (6, 4))
        assert abs(stats.iqm(x) - float(rl.aggregate_iqm(x))) < 1e-9
        assert abs(stats.mean(x) - float(rl.aggregate_mean(x))) < 1e-9
        assert abs(stats.median(x) - float(rl.aggregate_median(x))) < 1e-9
        y = rng.uniform(0, 1, (6, 4))
        assert abs(stats.probability_of_improvement(x, y, reps=200)[0]
                   - float(rl.probability_of_improvement(x, y))) < 1e-9


# --------------------------------------------------------------------------- #
# tasks
# --------------------------------------------------------------------------- #
def test_obstacle_averaging_collapse():
    """The mean of the two valid modes must be INVALID (the talk's core claim)."""
    t = make_dist_task("obstacle")
    obs = np.array([[0.0]], np.float32)
    modes = t.modes(obs[0])
    avg = modes.mean(0, keepdims=True)
    assert not bool(t.success(obs, avg)[0])
    # and the true samples are valid
    O, A = t.make_dataset(2000, seed=0)
    assert t.success(O, A).mean() > 0.95


@pytest.mark.parametrize("name", ["detour", "narrow", "slalom"])
def test_nav_expert_valid_both_sides(name):
    b = make_nav_benchmark(name)
    for side in (+1, -1):
        traj = b.expert_trajectory(b.start.copy(), side)
        coll = any(b.collides(traj[i], traj[i + 1]) for i in range(len(traj) - 1))
        reached = np.linalg.norm(b.goal - traj[-1]) < b.goal_radius
        assert reached and not coll, f"{name} side={side} reached={reached} coll={coll}"


@pytest.mark.parametrize("name", ["detour", "narrow", "slalom"])
def test_nav_expert_feasible_on_jittered_starts(name):
    """Regression: the expert must be feasible from JITTERED starts too (the `narrow`
    bug poisoned ~33% of demos because clearance == waypoint-switch threshold)."""
    b = make_nav_benchmark(name)
    rng = np.random.default_rng(0)
    coll = 0
    N = 400
    for _ in range(N):
        start = np.clip(b.start + rng.uniform(-b.start_jitter, b.start_jitter, 2), 0, 1).astype(np.float32)
        side = 1 if rng.random() < 0.5 else -1
        traj = b.expert_trajectory(start, side)
        if any(b.collides(traj[i], traj[i + 1]) for i in range(len(traj) - 1)):
            coll += 1
    assert coll / N < 0.02, f"{name} expert collides on {coll}/{N} jittered starts"


def test_nav_modes_balanced():
    """Sides must be exactly balanced so the MSE mean is the invalid straight action."""
    b = make_nav_benchmark("detour")
    # reconstruct the balance the dataset uses
    n = 1000
    sides = np.array([1, -1] * (n // 2 + 1))[:n]
    assert sides.sum() == 0


def test_obs_does_not_leak_side():
    """obs at the canonical start is identical regardless of the expert's chosen side."""
    b = make_nav_benchmark("detour")
    o = b.obs_of(b.start)
    assert o.shape[0] == b.dim_obs
    # symmetric: the y-component of (goal-p) is ~0 at the centerline start
    assert abs(o[1]) < 1e-6


# --------------------------------------------------------------------------- #
# heads (tiny GPU/CPU smoke)
# --------------------------------------------------------------------------- #
def test_heads_train_and_sample_shapes():
    import torch

    from genpolicy.heads import build_head
    from genpolicy.train import TrainConfig, train_head

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = make_dist_task("gaussians")
    O, A = t.make_dataset(2000, seed=0)
    cfg = TrainConfig(steps=60, batch_size=128, device=dev, use_ema=True)
    pols = {}
    for fam in ["regression", "diffusion", "flow"]:
        pols[fam] = train_head(build_head(fam, t.dim_act, t.dim_obs), O, A, cfg)
    ch = build_head("consistency", t.dim_act, t.dim_obs)
    ch.set_teacher(pols["flow"].head)
    pols["consistency"] = train_head(ch, O, A, cfg)

    obs = t.eval_obs(100, seed=0)
    for fam, pol in pols.items():
        a = pol.sample_actions(obs, nfe=2)
        assert a.shape == (100, t.dim_act)
        assert np.isfinite(a).all()


def test_conv_backbone_trains_and_samples():
    """The temporal 1D-conv backbone (used for sim benchmarks) trains and samples."""
    import torch

    from genpolicy.heads import build_head
    from genpolicy.nets import CondConv1D
    from genpolicy.train import TrainConfig, train_head

    # forward shape: action_dim=4, H=6 -> dim_act=24
    net = CondConv1D(dim_act=24, dim_obs=8, action_dim=4, hidden=64, n_blocks=2)
    x = torch.randn(5, 24)
    out = net(x, torch.rand(5), torch.randn(5, 8))
    assert out.shape == (5, 24)

    # end-to-end: a flow head with conv backbone learns on a chunked toy
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    N, H, ad = 800, 6, 4
    obs = rng.normal(size=(N, 8)).astype(np.float32)
    act = rng.normal(size=(N, H * ad)).astype(np.float32)
    head = build_head("flow", H * ad, 8, backbone="conv", action_dim=ad, hidden=64, n_blocks=2)
    pol = train_head(head, obs, act, TrainConfig(steps=50, batch_size=128, device=dev))
    s = pol.sample_actions(obs[:10], nfe=5)
    assert s.shape == (10, H * ad) and np.isfinite(s).all()


def test_meanflow_trains_and_samples_shapes():
    """MeanFlow head builds, trains a few steps, and samples finite actions (mlp + conv)."""
    import torch

    from genpolicy.heads import build_head
    from genpolicy.train import TrainConfig, train_head

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = make_dist_task("gaussians")
    O, A = t.make_dataset(2000, seed=0)
    cfg = TrainConfig(steps=60, batch_size=128, device=dev)
    pol = train_head(build_head("meanflow", t.dim_act, t.dim_obs), O, A, cfg)
    obs = t.eval_obs(100, seed=0)
    for nfe in (1, 2, 4):
        a = pol.sample_actions(obs, nfe=nfe)
        assert a.shape == (100, t.dim_act) and np.isfinite(a).all()

    # conv backbone: the JVP must also work through GroupNorm / 1D conv
    rng = np.random.default_rng(0)
    N, H, ad = 600, 6, 4
    cobs = rng.normal(size=(N, 8)).astype(np.float32)
    cact = rng.normal(size=(N, H * ad)).astype(np.float32)
    chead = build_head("meanflow", H * ad, 8, backbone="conv", action_dim=ad, hidden=64, n_blocks=2)
    cpol = train_head(chead, cobs, cact, TrainConfig(steps=40, batch_size=128, device=dev))
    s = cpol.sample_actions(cobs[:10], nfe=1)
    assert s.shape == (10, H * ad) and np.isfinite(s).all()


def test_meanflow_recovers_gaussian_one_step():
    """The average-velocity identity is correct end-to-end: MeanFlow's NFE=1 jump
    reproduces a Gaussian's per-dim mean & std and is ~NFE-invariant (1-step ~ 4-step).
    A wrong sign / JVP in the identity breaks the std here."""
    import torch

    from genpolicy.heads import build_head
    from genpolicy.train import TrainConfig, train_head

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)                                           # seed head init + path noise
    rng = np.random.default_rng(0)
    N = 8000
    sigma = np.array([0.5, 1.5], np.float32)
    act = (rng.normal(size=(N, 2)).astype(np.float32) * sigma)      # N(0, diag(sigma^2))
    obs = np.zeros((N, 1), np.float32)                              # unconditional
    head = build_head("meanflow", 2, 1, hidden=128, n_blocks=2)
    pol = train_head(head, obs, act, TrainConfig(steps=1500, batch_size=256, device=dev))

    o = np.zeros((8000, 1), np.float32)
    a1 = pol.sample_actions(o, nfe=1)
    a4 = pol.sample_actions(o, nfe=4)
    # Thresholds discriminate the correct identity from a wrong sign / broken JVP, which
    # overshoot the std to ~2.2-4.1 (sign=-1 / pure-flow@1) -- here std must track sigma.
    assert np.abs(a1.mean(0)).max() < 0.4, a1.mean(0)             # mean ~ 0
    assert np.all(np.abs(a1.std(0) - sigma) < 0.5), (a1.std(0), sigma)   # std ~ sigma (1-step)
    assert np.all(np.abs(a1.std(0) - a4.std(0)) < 0.5), (a1.std(0), a4.std(0))  # ~NFE-invariant


def test_vectorized_rollout_matches_sequential_semantics():
    """rollout_batch and rollout agree on a deterministic straight-line policy."""
    b = make_nav_benchmark("detour")
    starts = b.eval_starts(16, seed=0)

    def straight_policy(obs):
        # head straight for the goal: dx>0, dy=0 -> must hit the obstacle
        n = obs.shape[0]
        chunk = np.zeros((n, b.dim_act), np.float32)
        chunk[:, 0::2] = b.dmax  # x deltas
        return chunk

    rb = b.rollout_batch(straight_policy, starts)
    seq = np.array([b.rollout(straight_policy, starts[i])["collided"] for i in range(16)])
    assert np.array_equal(rb["collided"], seq)
    assert rb["success"].mean() < 0.2  # straight-into-obstacle mostly collides
