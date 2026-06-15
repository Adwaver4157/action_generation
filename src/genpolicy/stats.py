"""rliable-style robust statistics, implemented transparently in numpy/scipy.

These mirror Agarwal et al. 2021 ("Deep RL at the Edge of the Statistical
Precipice"): instead of comparing point estimates of the mean, we report

    * IQM (interquartile mean)  -- robust aggregate, less sensitive to outliers
    * stratified bootstrap CIs  -- honest uncertainty given few seeds
    * performance profiles      -- P(score > tau), the whole distribution
    * probability of improvement-- P(X > Y), how often one head beats another

Why re-implement instead of importing `rliable`?  (a) zero dependency / version
risk, (b) the talk argues *for statistical rigor*, so the audience should be able
to read exactly what each number means.  `tests/` cross-checks these against the
`rliable` package when it is installed.

Data convention
---------------
A head's scores live in a matrix `M` of shape (n_runs, n_tasks).  In our
experiment `n_runs` = seeds and `n_tasks` = benchmark variants; each entry is a
success rate in [0, 1].  Stratification is by task (column): the bootstrap
resamples *runs* with replacement independently within each task, which is the
rliable `StratifiedBootstrap` behaviour.
"""
from __future__ import annotations

import warnings
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.stats import trim_mean


# --------------------------------------------------------------------------- #
# Point aggregates
# --------------------------------------------------------------------------- #
def iqm(x: np.ndarray) -> float:
    """Interquartile mean = 25% trimmed mean (trims exactly 25% from each end).

    Uses scipy.stats.trim_mean to match rliable's `aggregate_iqm` EXACTLY,
    including the boundary-tie cases where a naive percentile mask diverges
    (e.g. success rates with many 0.0/1.0 ties)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    return float(trim_mean(x, 0.25))


def mean(x: np.ndarray) -> float:
    return float(np.asarray(x, dtype=np.float64).mean())


def median(x: np.ndarray) -> float:
    """rliable-compatible median: for a (runs, tasks) matrix, the median over the
    per-task mean scores; for a flat array, the plain median.  (IQM/mean use the
    overall pooled values, matching rliable's `aggregate_iqm`/`aggregate_mean`.)"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        return float(np.median(x.mean(axis=0)))
    return float(np.median(x))


AGGREGATES: Dict[str, Callable[[np.ndarray], float]] = {
    "iqm": iqm,
    "mean": mean,
    "median": median,
}


# --------------------------------------------------------------------------- #
# Stratified bootstrap
# --------------------------------------------------------------------------- #
def _warn_single_run(n_runs: int) -> None:
    if n_runs < 2:
        warnings.warn(
            "stratified bootstrap CI is undefined for a single run (n_runs<2): the "
            "interval collapses to zero width. Use >=2 seeds for a meaningful CI.",
            stacklevel=3,
        )


def _stratified_resample(M: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample runs (rows) with replacement, independently per task (column)."""
    n_runs, n_tasks = M.shape
    out = np.empty_like(M)
    for j in range(n_tasks):
        idx = rng.integers(0, n_runs, size=n_runs)
        out[:, j] = M[idx, j]
    return out


def stratified_bootstrap_ci(
    M: np.ndarray,
    agg: str | Callable[[np.ndarray], float] = "iqm",
    reps: int = 5000,
    ci: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (point_estimate, lo, hi) for an aggregate over a (runs, tasks) matrix.

    The point estimate is the aggregate on the observed matrix; the CI is the
    percentile interval of the aggregate over `reps` stratified bootstrap
    resamples.
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim == 1:
        M = M[:, None]
    _warn_single_run(M.shape[0])
    fn = AGGREGATES[agg] if isinstance(agg, str) else agg
    rng = np.random.default_rng(seed)
    point = fn(M)
    boot = np.empty(reps)
    for b in range(reps):
        boot[b] = fn(_stratified_resample(M, rng))
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(boot, [100 * alpha, 100 * (1 - alpha)])
    return float(point), float(lo), float(hi)


def aggregate_with_ci(
    scores: Dict[str, np.ndarray],
    agg: str = "iqm",
    reps: int = 5000,
    ci: float = 0.95,
    seed: int = 0,
) -> Dict[str, Tuple[float, float, float]]:
    """Aggregate-with-CI for several methods. `scores[name]` is a (runs, tasks) matrix."""
    return {
        name: stratified_bootstrap_ci(M, agg=agg, reps=reps, ci=ci, seed=seed)
        for name, M in scores.items()
    }


# --------------------------------------------------------------------------- #
# Performance profiles
# --------------------------------------------------------------------------- #
def performance_profile(
    M: np.ndarray,
    taus: np.ndarray,
    reps: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Run-score distribution: for each tau, the fraction of run-task cells with
    score > tau.  Returns point curve and bootstrap CI band over `taus`.
    """
    M = np.asarray(M, dtype=np.float64)
    _warn_single_run(M.shape[0])
    flat = M.ravel()
    taus = np.asarray(taus, dtype=np.float64)

    def profile(values: np.ndarray) -> np.ndarray:
        # P(score > tau): strictly greater, matching rliable's convention.
        return (values[None, :] > taus[:, None]).mean(axis=1)

    point = profile(flat)
    rng = np.random.default_rng(seed)
    boot = np.empty((reps, taus.size))
    for b in range(reps):
        boot[b] = profile(_stratified_resample(M, rng).ravel())
    alpha = (1.0 - ci) / 2.0
    lo = np.percentile(boot, 100 * alpha, axis=0)
    hi = np.percentile(boot, 100 * (1 - alpha), axis=0)
    return {"taus": taus, "point": point, "lo": lo, "hi": hi}


# --------------------------------------------------------------------------- #
# Probability of improvement
# --------------------------------------------------------------------------- #
def _prob_x_better_y(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) + 0.5 P(X == Y) via the Mann-Whitney U statistic (vectorized)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return float((gt + 0.5 * eq) / (x.size * y.size))


def probability_of_improvement(
    X: np.ndarray,
    Y: np.ndarray,
    reps: int = 5000,
    ci: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """P(X > Y) averaged across matched tasks, with stratified bootstrap CI.

    X, Y are (n_runs, n_tasks).  Per task we estimate P(X_task > Y_task) over the
    independent runs, then average across tasks (rliable's convention).
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim == 1:
        X, Y = X[:, None], Y[:, None]
    _warn_single_run(X.shape[0])
    n_tasks = X.shape[1]

    def stat(Xb, Yb) -> float:
        return float(np.mean([_prob_x_better_y(Xb[:, j], Yb[:, j]) for j in range(n_tasks)]))

    point = stat(X, Y)
    rng = np.random.default_rng(seed)
    boot = np.empty(reps)
    for b in range(reps):
        boot[b] = stat(_stratified_resample(X, rng), _stratified_resample(Y, rng))
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(boot, [100 * alpha, 100 * (1 - alpha)])
    return float(point), float(lo), float(hi)


# --------------------------------------------------------------------------- #
# Distributional diagnostics for the multimodality figure
# --------------------------------------------------------------------------- #
def mode_coverage(samples: np.ndarray, modes: np.ndarray, radius: float) -> float:
    """Fraction of ground-truth modes that have >=1 sample within `radius`."""
    samples = np.asarray(samples)
    modes = np.asarray(modes)
    d = np.linalg.norm(samples[:, None, :] - modes[None, :, :], axis=-1)  # (S, K)
    covered = (d.min(axis=0) <= radius)
    return float(covered.mean())


def fraction_in_deadzone(samples: np.ndarray, center: np.ndarray, radius: float) -> float:
    """Fraction of samples landing in a forbidden 'averaged' region (collision proxy)."""
    samples = np.asarray(samples)
    d = np.linalg.norm(samples - np.asarray(center)[None, :], axis=-1)
    return float((d <= radius).mean())
