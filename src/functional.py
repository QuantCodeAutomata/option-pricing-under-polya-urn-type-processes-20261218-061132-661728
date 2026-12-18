"""Path-dependent claims on n-step Polya-urn trees and on the limiting model (paper Section 3.6,
Theorem 3.20, Corollaries 3.21-3.22; discrete reflection formula of Example 2.13)."""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import norm

from src.limit_model import Prior, Lambda, log_H
from src.measures import Measure
from src.simulation import bridge_survival, chunks, simulate_x, stock_paths
from src.tree import Tree


def lattice_barrier_index(beta: float, h: float) -> int:
    """Lattice barrier b_n = ceil(beta / h_n) for the scaled variable X^(n) = h_n (R - W) (Corollary 3.22)."""
    return int(np.ceil(beta / h))


def discrete_lattice_barrier_price(tree: Tree, barrier_b: int, payoff) -> float:
    """E^Q[G(S_n) 1{max_t (R_t - W_t) < b}] = sum_{k < (n+b)/2} G(s(k, n-k)) (C(n,k) - C(n,k-b)) m_q(k)
    (Proposition 2.12 with the reflection count of Example 2.13); ``payoff`` maps terminal prices to payoffs."""
    n = tree.depth
    k = np.arange(n + 1)
    s_k = np.exp(tree.log_s[tree.r0 + k, tree.w0 + n - k])
    log_mq = tree.log_mom_q[tree.r0 + k, tree.w0 + n - k] - tree.log_mom_q[tree.r0, tree.w0]
    log_binom = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    # C(n,k) m_q(k) and the reflected ratio C(n,k-b)/C(n,k) are formed in logs: C(n,k) overflows for n > ~1000
    log_ratio = np.where(k >= barrier_b, gammaln(k + 1) + gammaln(n - k + 1) - gammaln(np.maximum(k - barrier_b, 0) + 1)
                         - gammaln(n - np.maximum(k - barrier_b, 0) + 1), -np.inf)
    weights = np.exp(log_binom + log_mq) * (1.0 - np.exp(log_ratio))
    return float(np.dot(np.where(2 * k - n < barrier_b, weights, 0.0), payoff(s_k)))


def continuous_lattice_barrier_price(q: Prior, a: Prior, T: float, S0: float, beta: float, payoff) -> float:
    """Corollary 3.22(i): int_{-inf}^{beta} G(S0 Lambda(T,x)) (phi_T(x) - phi_T(x - 2 beta)) H_q(T,x) dx."""
    def integrand(x: float) -> float:
        refl = norm.pdf(x, scale=np.sqrt(T)) - norm.pdf(x - 2.0 * beta, scale=np.sqrt(T))
        return float(payoff(S0 * Lambda(q, a, T, x)) * refl * np.exp(log_H(q, T, x)))

    lo = -12.0 * np.sqrt(T) - 12.0 * np.max(np.abs(q.a)) * T
    return float(quad(integrand, lo, beta, epsabs=1e-12, epsrel=1e-12, limit=500)[0])


def _step_chunk(n_steps: int, chunk: int) -> int:
    """Chunk size keeping a (chunk x n_steps) float64 array near 100 MB."""
    return int(max(1000, min(chunk, 12_000_000 // n_steps)))


def tree_path_statistics(tree: Tree, n_paths: int, rng: np.random.Generator, chunk: int) -> dict[str, np.ndarray]:
    """Exact simulation of tree paths: draw x ~ mu_q, then i.i.d. Bernoulli(x) increments (de Finetti, Section 2.4).

    Returns per path the arithmetic average (1/n) sum_{j=1}^n S_j, the terminal price S_n, max_j S_j (j = 0..n) and
    max_j (R_j - W_j).  Node prices are the closed-form ratios s(R_j, W_j) of the tree.
    """
    n = tree.depth
    j = np.arange(1, n + 1)
    out: dict[str, list[np.ndarray]] = {"asian": [], "S_T": [], "max_S": [], "max_walk": []}
    for size in chunks(n_paths, _step_chunk(n, chunk)):
        x = tree.mu_q.sample(rng, size)
        ups = np.cumsum(rng.random((size, n)) < x[:, None], axis=1)
        S = np.exp(tree.log_s[tree.r0 + ups, tree.w0 + j[None, :] - ups])
        out["asian"].append(S.mean(axis=1))
        out["S_T"].append(S[:, -1])
        out["max_S"].append(np.maximum(S.max(axis=1), tree.s0))
        out["max_walk"].append((2 * ups - j[None, :]).max(axis=1))
    return {k: np.concatenate(v) for k, v in out.items()}


def continuous_path_statistics(q: Prior, a: Prior, T: float, S0: float, n_steps: int, n_paths: int,
                               rng: np.random.Generator, chunk: int, lattice_barriers: tuple[float, ...],
                               stock_barriers: tuple[float, ...], stock_curves: dict[float, np.ndarray]) -> dict[str, np.ndarray]:
    """Simulate X_t = B_t + theta t, theta ~ nu_q (exact increments), S_t = S0 Lambda(t, X_t) on a fine grid.

    Returns per path the trapezoidal average (1/T) int S dt, S_T and, for each barrier, the Brownian-bridge survival
    probability of staying below it between grid points (X < beta for lattice barriers, S < B through the boundary
    psi(t, B) for stock barriers); expectations of payoff x survival are unbiased for the continuous claim.
    """
    t = np.linspace(0.0, T, n_steps + 1)
    dt = T / n_steps
    out: dict[str, list[np.ndarray]] = {"asian": [], "S_T": []}
    for beta in lattice_barriers:
        out[f"lat_{beta}"] = []
    for B in stock_barriers:
        out[f"stk_{B}"] = []
    for size in chunks(n_paths, _step_chunk(n_steps, chunk)):
        _, X = simulate_x(q, T, n_steps, size, rng)
        S = stock_paths(q, a, t, X, S0)
        out["asian"].append(np.trapz(S, dx=dt, axis=1) / T)
        out["S_T"].append(S[:, -1])
        for beta in lattice_barriers:
            out[f"lat_{beta}"].append(bridge_survival(X, np.full(n_steps + 1, beta), dt))
        for B in stock_barriers:
            out[f"stk_{B}"].append(bridge_survival(X, stock_curves[B], dt))
        del X, S
    return {k: np.concatenate(v) for k, v in out.items()}
