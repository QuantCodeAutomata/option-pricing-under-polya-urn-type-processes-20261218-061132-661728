"""European and path-dependent pricing on the Polya-urn tree (paper Sections 2.3-2.4)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.special import comb, gammaln, xlog1py, xlogy

from src.measures import Measure
from src.tree import Tree, enumerate_paths, path_prices, path_probabilities, terminal_prices


def log_binom(n: int, k: np.ndarray) -> np.ndarray:
    """log C(n, k) for integer arrays k in 0..n."""
    k = np.asarray(k, dtype=float)
    return gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)


def terminal_law(tree: Tree, under_alpha: bool = False) -> np.ndarray:
    """P(R_T - R_0 = k) = C(T,k) int x^k (1-x)^{T-k} mu_hat(dx), k = 0..T (Theorem 2.6, eqs. (2.20), (2.34)).

    Uses the closed-form/log-domain moments of the posterior measure mu_hat = x^{R_0}(1-x)^{W_0} mu / norm,
    i.e. the ratio m(R_0+k, W_0+T-k) / m(R_0, W_0).
    """
    lm = tree.log_mom_a if under_alpha else tree.log_mom_q
    k = np.arange(tree.depth + 1)
    return np.exp(log_binom(tree.depth, k) + lm[tree.r0 + k, tree.w0 + tree.depth - k] - lm[tree.r0, tree.w0])


def terminal_law_quadrature(mu: Measure, depth: int, r0: int = 0, w0: int = 0) -> np.ndarray:
    """Same law as ``terminal_law`` but as a binomial mixture integrated against the posterior measure mu_hat.

    Evaluates int Bin(k; T, x) mu_hat(dx) for every k with the measure's own integration rule
    (Gauss-Jacobi for Beta, direct summation for atoms, quad for general densities).
    """
    post = mu.posterior(r0, w0)
    k = np.arange(depth + 1)
    out = np.empty(depth + 1)
    for i in k:
        out[i] = post.expect(
            lambda x, i=i: np.exp(log_binom(depth, np.array(i)) + xlogy(i, x) + xlog1py(depth - i, -x))
        )
    return out


def general_price(tree: Tree, payoff_by_k: np.ndarray) -> float:
    """Theorem 2.6: pi(F) = sum_k F(k) Q(R_T - R_0 = k) for a payoff F of the number of up-moves."""
    f = np.asarray(payoff_by_k, dtype=float)
    if f.shape != (tree.depth + 1,):
        raise ValueError("payoff_by_k must have length depth + 1")
    return float(np.dot(f, terminal_law(tree)))


def call_price_closed_form(tree: Tree, strike: float) -> dict[str, float]:
    """Theorem 2.9: pi_K = S_0 Q^alpha(S_T > K) - K Q(S_T > K) with the explicit in-the-money index set."""
    itm = terminal_prices(tree) > strike
    q_alpha = float(terminal_law(tree, under_alpha=True)[itm].sum())
    q_q = float(terminal_law(tree)[itm].sum())
    return {"price": tree.s0 * q_alpha - strike * q_q, "Q_alpha": q_alpha, "Q": q_q, "n_itm": int(itm.sum())}


def call_price_direct(tree: Tree, strike: float) -> float:
    """E^Q[(S_T - K)_+] by summing the terminal law against the call payoff (Theorem 2.6 with F = call)."""
    return general_price(tree, np.maximum(terminal_prices(tree) - strike, 0.0))


def mc_terminal_counts(mu: Measure, depth: int, n_paths: int, rng: np.random.Generator, r0: int = 0, w0: int = 0) -> np.ndarray:
    """Draw x ~ mu_hat then k ~ Binomial(T, x): exact sampling of R_T - R_0 (paper Section 2.4, de Finetti mixture)."""
    x = mu.posterior(r0, w0).sample(rng, n_paths)
    return rng.binomial(depth, x)


def mc_price(tree: Tree, payoff_by_k: np.ndarray, n_paths: int, rng: np.random.Generator) -> tuple[float, float]:
    """Monte Carlo estimate of E^Q[F(R_T - R_0)] and its standard error using exact de Finetti sampling."""
    k = mc_terminal_counts(tree.mu_q, tree.depth, n_paths, rng, tree.r0, tree.w0)
    vals = np.asarray(payoff_by_k, dtype=float)[k]
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(n_paths))


def mc_prob_alpha(tree: Tree, itm: np.ndarray, n_paths: int, rng: np.random.Generator) -> tuple[float, float]:
    """Monte Carlo estimate of Q^alpha(S_T in itm set) sampling x ~ mu_hat_alpha."""
    k = mc_terminal_counts(tree.mu_alpha, tree.depth, n_paths, rng, tree.r0, tree.w0)
    ind = itm[k].astype(float)
    return float(ind.mean()), float(ind.std(ddof=1) / np.sqrt(n_paths))


def likelihood_ratio_check(tree: Tree) -> dict[str, float]:
    """Verify (2.34)-(2.35): every path with k up-moves has probability int x^k(1-x)^{T-k} mu_hat_q(dx), and
    S_t/S_0 = ratio of the two de Finetti mixtures = dQ^alpha/dQ on F_t.  Exhaustive over all 2^T paths (T <= 20)."""
    eps = enumerate_paths(tree.depth)
    pq = path_probabilities(tree, eps)
    pa = path_probabilities(tree, eps, under_alpha=True)
    k = eps.sum(axis=1)
    mq = np.exp(tree.log_mom_q[tree.r0 + k, tree.w0 + tree.depth - k] - tree.log_mom_q[tree.r0, tree.w0])
    ma = np.exp(tree.log_mom_a[tree.r0 + k, tree.w0 + tree.depth - k] - tree.log_mom_a[tree.r0, tree.w0])
    st = path_prices(tree, eps)
    return {
        "path_prob_vs_moment_max_abs": float(np.abs(pq - mq).max()),
        "path_prob_alpha_vs_moment_max_abs": float(np.abs(pa - ma).max()),
        "likelihood_ratio_vs_price_max_rel": float(np.abs(st / tree.s0 - pa / pq).max()),
        "likelihood_ratio_vs_mixture_ratio_max_rel": float(np.abs(ma / mq - st / tree.s0).max()),
        "total_prob_q": float(pq.sum()),
        "total_prob_alpha": float(pa.sum()),
        "martingale_E_ST_minus_S0": float(np.dot(pq, st) - tree.s0),
    }


# ----- Path-dependent claims (Proposition 2.12, Example 2.13) -----


def path_count(phi: Callable[[np.ndarray], np.ndarray], depth: int) -> np.ndarray:
    """N_Phi(k) = sum_{|eps| = k} Phi(eps) by exhaustive enumeration of the 2^depth paths."""
    eps = enumerate_paths(depth)
    vals = np.asarray(phi(eps), dtype=float)
    return np.bincount(eps.sum(axis=1), weights=vals, minlength=depth + 1)


def separation_prices(counts: np.ndarray, tree: Tree) -> tuple[float, float]:
    """Proposition 2.12: E^Q[Phi] = sum_k N(k) m_q(k), E^Q[S_T Phi] = S_0 sum_k N(k) m_alpha(k),
    with m_.(k) = int x^k (1-x)^{T-k} mu_hat_.(dx)."""
    k = np.arange(tree.depth + 1)
    idx = (tree.r0 + k, tree.w0 + tree.depth - k)
    mq = np.exp(tree.log_mom_q[idx] - tree.log_mom_q[tree.r0, tree.w0])
    ma = np.exp(tree.log_mom_a[idx] - tree.log_mom_a[tree.r0, tree.w0])
    return float(np.dot(counts, mq)), float(tree.s0 * np.dot(counts, ma))


def knockout_phi(barrier_b: int) -> Callable[[np.ndarray], np.ndarray]:
    """Indicator of max_{t<=T}(R_t - W_t) < b along each path (Example 2.13), with R_t - W_t = sum(2 eps - 1)."""

    def phi(eps: np.ndarray) -> np.ndarray:
        walk = np.cumsum(2 * eps.astype(np.int64) - 1, axis=1)
        return (walk.max(axis=1) < barrier_b).astype(float)

    return phi


def reflection_count(depth: int, barrier_b: int) -> np.ndarray:
    """Example 2.13 reflection-principle count N(k) = C(T,k) - C(T,k-b) for 2k - T < b, zero otherwise."""
    k = np.arange(depth + 1)
    cnt = comb(depth, k, exact=False)
    refl = np.where(k - barrier_b >= 0, comb(depth, np.maximum(k - barrier_b, 0), exact=False), 0.0)
    return np.where(2 * k - depth < barrier_b, cnt - refl, 0.0)
