"""Implied binomial trees extendable to all maturities (Proposition 2.14, Remark 2.15).

Given terminal probabilities p_k = Q(R_N = k) and prices s_k, the tree is a Polya-urn tree of Theorem 2.3 iff there are
probability measures mu_q, mu_alpha on [0,1] with
    p_k = C(N,k) int x^k (1-x)^(N-k) mu_q(dx),   s_k p_k / S_0 = C(N,k) int x^k (1-x)^(N-k) mu_alpha(dx)
(truncated Hausdorff moment problem).  The measures are searched on a grid of cell centres as a linear feasibility
problem in the cell masses (scipy.optimize.linprog, HiGHS).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.special import comb

from src.measures import DiscreteMeasure


def grid_points(n_cells: int) -> np.ndarray:
    """Cell centres of a uniform partition of [0, 1]."""
    return (np.arange(n_cells) + 0.5) / n_cells


def bernstein_matrix(n: int, x: np.ndarray) -> np.ndarray:
    """B[k, j] = C(n,k) x_j^k (1-x_j)^(n-k): Binomial(n, x_j) probabilities, shape (n+1, len(x))."""
    k = np.arange(n + 1)[:, None]
    return comb(n, k) * x[None, :] ** k * (1.0 - x[None, :]) ** (n - k)


@dataclass
class MomentFit:
    """Result of the moment feasibility problem."""

    masses: np.ndarray  # cell masses w_j >= 0 (sum 1)
    residual_l1: float  # min sum_k |sum_j w_j B_kj - target_k|
    residual_max: float  # max_k of the same residual at the optimum
    feasible: bool


def fit_mixing_measure(target: np.ndarray, x: np.ndarray, tol: float) -> MomentFit:
    """min ||B w - target||_1 over w >= 0, sum w = 1 (linear program with split residuals)."""
    target = np.asarray(target, dtype=float)
    n = len(target) - 1
    B = bernstein_matrix(n, x)
    m, J = B.shape
    c = np.concatenate([np.zeros(J), np.ones(2 * m)])
    A_eq = np.vstack(
        [
            np.hstack([B, np.eye(m), -np.eye(m)]),
            np.concatenate([np.ones(J), np.zeros(2 * m)])[None, :],
        ]
    )
    b_eq = np.concatenate([target, [1.0]])
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(f"linprog failed: {res.message}")
    w = np.clip(res.x[:J], 0.0, None)
    w /= w.sum()
    resid = np.abs(B @ w - target)
    return MomentFit(w, float(resid.sum()), float(resid.max()), bool(resid.max() <= tol))


def recovered_measure(fit: MomentFit, x: np.ndarray) -> DiscreteMeasure:
    """Discrete mixing measure on the grid carrying the fitted masses (zero-mass cells dropped)."""
    keep = fit.masses > 1e-14
    return DiscreteMeasure(x[keep], fit.masses[keep] / fit.masses[keep].sum())
