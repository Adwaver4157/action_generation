"""Nav2D: a minimal closed-loop policy benchmark in [0,1]^2.

A point agent must reach a goal without hitting circular obstacles.  Expert demos
are deliberately **bimodal**: each demo detours *left or right* around the
obstacle(s).  This injects the exact phenomenon the talk hinges on -- a unimodal
(MSE) policy must average the two routes and drive straight into the obstacle,
while a generative head can commit to one route.

The policy is a generative *action-chunk* model: it predicts H future position
deltas, of which we execute `H_exec` before re-planning (receding horizon).  This
makes NFE / latency a closed-loop cost and lets errors accumulate -- the
robot-specific framing from PLAN Part 3.

Three variants give the rliable "benchmarks" and drive an honest rank reversal:
  detour  : one obstacle, wide berth   -- near-straight routes (flow-friendly).
  narrow  : one fat obstacle, tight berth, bigger steps -- NFE pressure, sharp modes.
  slalom  : two obstacles, S-curve     -- curved routes (low-NFE straight maps cut corners).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np


def _seg_disk_hit(a: np.ndarray, b: np.ndarray, c: np.ndarray, r: float) -> bool:
    """Does segment a->b come within radius r of disk center c?"""
    ab = b - a
    t = 0.0
    denom = float(ab @ ab)
    if denom > 1e-12:
        t = float(np.clip((c - a) @ ab / denom, 0.0, 1.0))
    closest = a + t * ab
    return float(np.linalg.norm(closest - c)) <= r


@dataclass
class NavBenchmark:
    name: str
    start: np.ndarray
    goal: np.ndarray
    obstacles: np.ndarray  # (M, 3): cx, cy, r
    via_offset: float = 0.30
    slalom: bool = False
    dmax: float = 0.045
    goal_radius: float = 0.06
    start_jitter: float = 0.05
    max_steps: int = 80
    family: str = "nav"

    H: int = 8  # predicted action-chunk length
    H_exec: int = 4  # executed steps before re-planning

    @property
    def num_obs(self) -> int:
        return self.obstacles.shape[0]

    @property
    def dim_obs(self) -> int:
        return 2 + 3 * self.num_obs  # (goal-p), then (c-p, r) per obstacle

    @property
    def dim_act(self) -> int:
        return 2 * self.H

    # ------------------------------------------------------------------ #
    def obs_of(self, p: np.ndarray) -> np.ndarray:
        parts = [self.goal - p]
        for (cx, cy, r) in self.obstacles:
            parts.append(np.array([cx, cy]) - p)
            parts.append(np.array([r]))
        return np.concatenate(parts).astype(np.float32)

    def collides(self, a: np.ndarray, b: np.ndarray) -> bool:
        return any(_seg_disk_hit(a, b, np.array([cx, cy]), r) for cx, cy, r in self.obstacles)

    # ------------------------------------------------------------------ #
    def _waypoints(self, side: int) -> List[np.ndarray]:
        s2g = self.goal - self.start
        perp = np.array([-s2g[1], s2g[0]])
        perp = perp / (np.linalg.norm(perp) + 1e-9)
        if self.slalom:
            # The two obstacles touch at the centerline, so the route must bow to
            # ONE side over both of them (over vs under = the two modes).  A longer,
            # more sharply-turning detour than `detour` -- harder, but still bimodal.
            c1 = self.obstacles[0, :2]
            c2 = self.obstacles[1, :2]
            return [
                self.start,
                c1 + side * perp * self.via_offset,
                c2 + side * perp * self.via_offset,
                self.goal,
            ]
        c = self.obstacles[0, :2]
        return [self.start, c + side * perp * self.via_offset, self.goal]

    def expert_trajectory(self, start: np.ndarray, side: int) -> np.ndarray:
        """Reactive controller following the side-specific waypoints. Returns (T,2)."""
        wps = [w.copy() for w in self._waypoints(side)]
        wps[0] = start.copy()
        p = start.copy()
        traj = [p.copy()]
        wi = 1
        for _ in range(self.max_steps):
            target = wps[wi]
            d = target - p
            dist = float(np.linalg.norm(d))
            if dist < 1.5 * self.dmax and wi < len(wps) - 1:
                wi += 1
                continue
            step = (d / (dist + 1e-9)) * min(self.dmax, dist)
            p = np.clip(p + step, 0.0, 1.0)
            traj.append(p.copy())
            if wi == len(wps) - 1 and float(np.linalg.norm(self.goal - p)) < self.goal_radius:
                break
        return np.asarray(traj, dtype=np.float32)

    # ------------------------------------------------------------------ #
    def make_dataset(self, n_demos: int, seed: int):
        """Roll out the bimodal expert and collect (obs, H-step delta chunk) pairs."""
        rng = np.random.default_rng(seed)
        obs_list, act_list = [], []
        # exactly-balanced sides: the conditional mean is then the (invalid)
        # straight-ahead action, so an MSE policy provably has to average two
        # valid routes into a collision -- the "平均の破綻" of PLAN Part 3.
        sides = np.array([1, -1] * (n_demos // 2 + 1))[:n_demos]
        rng.shuffle(sides)
        n_skipped = 0
        for i in range(n_demos):
            start = np.clip(
                self.start + rng.uniform(-self.start_jitter, self.start_jitter, size=2),
                0.0, 1.0,
            ).astype(np.float32)
            side = int(sides[i])
            traj = self.expert_trajectory(start, side)
            # guard: never let an infeasible expert poison the dataset (the bug that
            # made `narrow` collide ~33% of the time on jittered starts).
            if any(self.collides(traj[t], traj[t + 1]) for t in range(len(traj) - 1)):
                n_skipped += 1
                continue
            deltas = np.diff(traj, axis=0)  # (T-1, 2)
            T = deltas.shape[0]
            for t in range(T):
                chunk = np.zeros((self.H, 2), dtype=np.float32)
                k = min(self.H, T - t)
                chunk[:k] = deltas[t : t + k]
                obs_list.append(self.obs_of(traj[t]))
                act_list.append(chunk.reshape(-1))
        if n_skipped > 0.02 * n_demos:
            import warnings
            warnings.warn(
                f"[nav:{self.name}] expert infeasible on {n_skipped}/{n_demos} jittered "
                f"starts; raise via_offset or lower dmax.", stacklevel=2)
        return np.asarray(obs_list, np.float32), np.asarray(act_list, np.float32)

    # ------------------------------------------------------------------ #
    def eval_starts(self, n: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(777 + seed)
        return np.clip(
            self.start[None, :] + rng.uniform(-self.start_jitter, self.start_jitter, size=(n, 2)),
            0.0, 1.0,
        ).astype(np.float32)

    def rollout(
        self,
        policy: Callable[[np.ndarray], np.ndarray],
        start: np.ndarray,
        timer: Optional[Callable[[], float]] = None,
    ) -> dict:
        """Run one closed-loop episode.

        `policy(obs[1,do]) -> chunk[1, 2H]` returns the predicted delta chunk in raw
        action space.  We execute H_exec deltas, then re-plan.  If `timer` is given
        it is called around each policy() call to measure action latency.
        """
        import time

        p = start.astype(np.float32).copy()
        traj = [p.copy()]
        collided = False
        latencies: List[float] = []
        steps = 0
        # max_steps is the executed-step budget; each re-plan executes H_exec steps,
        # so cap re-plans accordingly (matches rollout_batch's macro_iters).
        for _ in range(self.max_steps // self.H_exec + 1):
            obs = self.obs_of(p)[None, :]
            t0 = time.perf_counter()
            chunk = policy(obs)[0].reshape(self.H, 2)
            latencies.append(time.perf_counter() - t0)
            for j in range(self.H_exec):
                nxt = np.clip(p + np.clip(chunk[j], -self.dmax * 1.5, self.dmax * 1.5), 0.0, 1.0)
                if self.collides(p, nxt):
                    collided = True
                    p = nxt
                    break
                p = nxt
                traj.append(p.copy())
                steps += 1
                if float(np.linalg.norm(self.goal - p)) < self.goal_radius:
                    break
            if collided or float(np.linalg.norm(self.goal - p)) < self.goal_radius:
                break
        success = (not collided) and float(np.linalg.norm(self.goal - p)) < self.goal_radius
        return {
            "success": bool(success),
            "collided": bool(collided),
            "steps": steps,
            "latency": float(np.median(latencies)) if latencies else float("nan"),
            "trajectory": np.asarray(traj),
        }

    # ------------------------------------------------------------------ #
    def _obs_batch(self, P: np.ndarray) -> np.ndarray:
        """Vectorized obs for many agents at once. P: (N,2) -> (N, dim_obs)."""
        parts = [self.goal[None, :] - P]
        for (cx, cy, r) in self.obstacles:
            parts.append(np.array([cx, cy])[None, :] - P)
            parts.append(np.full((P.shape[0], 1), r, np.float32))
        return np.concatenate(parts, axis=1).astype(np.float32)

    def _collides_batch(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Segment A->B vs every obstacle, vectorized over N. Returns (N,) bool."""
        hit = np.zeros(A.shape[0], dtype=bool)
        ab = B - A
        denom = np.einsum("ij,ij->i", ab, ab)
        denom = np.where(denom > 1e-12, denom, 1.0)
        for (cx, cy, r) in self.obstacles:
            c = np.array([cx, cy])
            t = np.clip(np.einsum("ij,ij->i", c[None, :] - A, ab) / denom, 0.0, 1.0)
            closest = A + t[:, None] * ab
            d = np.linalg.norm(closest - c[None, :], axis=1)
            hit |= d <= r
        return hit

    def rollout_batch(self, policy: Callable[[np.ndarray], np.ndarray], starts: np.ndarray) -> dict:
        """Run N episodes in parallel (one batched policy call per re-plan).

        Same dynamics/semantics as `rollout`, but vectorized so the generative head
        samples all N envs in a single forward batch -- the fast path used for
        success-rate evaluation.
        """
        P = starts.astype(np.float32).copy()
        N = P.shape[0]
        done = np.zeros(N, bool)
        collided = np.zeros(N, bool)
        success = np.zeros(N, bool)
        macro_iters = self.max_steps // self.H_exec + 1
        for _ in range(macro_iters):
            if done.all():
                break
            chunk = policy(self._obs_batch(P)).reshape(N, self.H, 2)
            for j in range(self.H_exec):
                act = ~done
                if not act.any():
                    break
                step = np.clip(chunk[:, j], -self.dmax * 1.5, self.dmax * 1.5)
                nxt = np.clip(P + step, 0.0, 1.0)
                hit = self._collides_batch(P, nxt) & act
                P = np.where((act & ~hit)[:, None], nxt, P)
                collided |= hit
                done |= hit
                reached = act & ~hit & (np.linalg.norm(self.goal[None, :] - P, axis=1) < self.goal_radius)
                success |= reached
                done |= reached
        return {"success": success, "collided": collided}


# --------------------------------------------------------------------------- #
_BENCHMARKS = {
    "detour": lambda: NavBenchmark(
        name="detour",
        start=np.array([0.10, 0.50], np.float32),
        goal=np.array([0.90, 0.50], np.float32),
        obstacles=np.array([[0.50, 0.50, 0.13]], np.float32),
        via_offset=0.30, dmax=0.045, max_steps=80,
    ),
    "narrow": lambda: NavBenchmark(
        name="narrow",
        start=np.array([0.10, 0.50], np.float32),
        goal=np.array([0.90, 0.50], np.float32),
        obstacles=np.array([[0.50, 0.50, 0.18]], np.float32),
        # via_offset must clear the fat disk with margin for the waypoint-switch
        # corner-cut: clearance = via_offset - r must exceed 1.5*dmax. With r=0.18,
        # dmax=0.06 that needs via_offset > 0.27; 0.27 grazes (~33% expert collisions
        # on jittered starts), so we use 0.33 (verified 0% expert collisions).
        via_offset=0.33, dmax=0.060, max_steps=70, goal_radius=0.06,
    ),
    "slalom": lambda: NavBenchmark(
        name="slalom",
        start=np.array([0.10, 0.50], np.float32),
        goal=np.array([0.90, 0.50], np.float32),
        obstacles=np.array([[0.38, 0.50, 0.12], [0.62, 0.50, 0.12]], np.float32),
        via_offset=0.27, slalom=True, dmax=0.045, max_steps=95,
    ),
}


def make_nav_benchmark(name: str) -> NavBenchmark:
    if name not in _BENCHMARKS:
        raise KeyError(f"unknown nav benchmark {name!r}; have {list(_BENCHMARKS)}")
    return _BENCHMARKS[name]()


NAV_BENCHMARKS = list(_BENCHMARKS.keys())
