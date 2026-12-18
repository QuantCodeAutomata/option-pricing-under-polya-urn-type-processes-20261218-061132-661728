"""Monte Carlo simulation of the limiting model X_t = B_t + theta t, S_t = S_0 Lambda(t, X_t) (Section 3.3)."""

from __future__ import annotations

from typing import Iterator

import numpy as np
from scipy.optimize import brentq

from src.limit_model import Prior, log_Lambda


def chunks(n_paths: int, chunk: int) -> Iterator[int]:
    """Sizes of consecutive chunks that sum to n_paths."""
    done = 0
    while done < n_paths:
        size = min(chunk, n_paths - done)
        yield size
        done += size


def time_grid(T: float, n_steps: int) -> np.ndarray:
    """Uniform grid 0 = t_0 < ... < t_n = T."""
    return np.linspace(0.0, T, n_steps + 1)


def simulate_x(theta_prior: Prior, T: float, n_steps: int, n_paths: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw theta ~ theta_prior and X on the grid with exact Brownian increments: X_t = B_t + theta t.

    Returns (theta, X) with X of shape (n_paths, n_steps + 1) and X[:, 0] = 0.
    """
    dt = T / n_steps
    theta = theta_prior.sample(rng, n_paths)
    dB = np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    X = np.zeros((n_paths, n_steps + 1))
    np.cumsum(dB + theta[:, None] * dt, axis=1, out=X[:, 1:])
    return theta, X


def stock_paths(q: Prior, a: Prior, t: np.ndarray, X: np.ndarray, S0: float) -> np.ndarray:
    """S_t = S_0 Lambda(t, X_t) on the grid (paper Section 3.3)."""
    return S0 * np.exp(log_Lambda(q, a, t[None, :], X))


def barrier_curve(q: Prior, a: Prior, t: np.ndarray, S0: float, B: float, x_max: float = 1e4) -> np.ndarray:
    """Boundary b(t) = psi(t, B) in the X coordinate with S0 Lambda(t, b(t)) = B (Lambda is increasing in x under
    likelihood-ratio ordering); a barrier above the range of Lambda at some t is returned as +inf."""
    target = np.log(B / S0)
    out = np.empty_like(t)
    for i, ti in enumerate(t):
        out[i] = _solve_x(q, a, float(ti), target, x_max)
    return out


def _solve_x(q: Prior, a: Prior, t: float, target: float, x_max: float) -> float:
    """Root of log Lambda(t, x) = target; +inf / -inf if the level lies above / below the range of Lambda(t, .)."""
    f = lambda x: float(log_Lambda(q, a, t, x)) - target
    hi = 1.0
    while f(hi) < 0 and hi < x_max:
        hi *= 2.0
    if f(hi) < 0:
        return np.inf
    if f(-hi) > 0:
        return -np.inf
    return float(brentq(f, -hi, hi, xtol=1e-13, rtol=1e-14))


def bridge_survival(X: np.ndarray, boundary: np.ndarray, dt: float) -> np.ndarray:
    """Probability that the continuous path stays below the boundary given its values on the grid.

    Uses the Brownian-bridge crossing probability exp(-2 (b_i - X_i)(b_{i+1} - X_{i+1}) / dt) of a linearised
    boundary on each step; paths already at or above the boundary on the grid have survival 0.
    """
    gap = boundary[None, :] - X
    alive = np.all(gap > 0.0, axis=1)
    cross = np.exp(-2.0 * gap[:, :-1] * gap[:, 1:] / dt)
    surv = np.prod(1.0 - np.clip(cross, 0.0, 1.0), axis=1)
    return np.where(alive, surv, 0.0)


def invert_lambda(q: Prior, a: Prior, t: float, levels: np.ndarray, x_max: float = 200.0, n_iter: int = 100) -> np.ndarray:
    """Vectorised bisection for psi(t, s): the x with Lambda(t, x) = levels (Lambda increasing in x, Proposition 3.14).

    Levels outside the range of Lambda(t, .) are returned as +/- x_max.
    """
    levels = np.asarray(levels, dtype=float)
    target = np.log(levels)
    lo = np.full(levels.shape, -x_max)
    hi = np.full(levels.shape, x_max)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        below = log_Lambda(q, a, t, mid) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)
