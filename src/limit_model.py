"""Continuous-time limiting model of paper Section 3.

Priors nu_q, nu_alpha on the drift variable theta are Gaussian mixtures (point masses have zero variance):

    nu = sum_i w_i N(a_i, v_i),   H(t, x) = int exp(theta x - theta^2 t / 2) nu(dtheta)   (paper Section 3.2)
    Lambda = H_alpha / H_q,   m_.(t, x) = d/dx ln H_.(t, x),   sigma = m_alpha - m_q   (Proposition 3.8).

For a component N(a, v):  H_i(t, x) = (1+vt)^{-1/2} exp((v x^2 + 2 a x - a^2 t) / (2 (1+vt))).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr


@dataclass(frozen=True)
class Prior:
    """Gaussian-mixture prior on the drift: weights w_i, means a_i, variances v_i >= 0 (v_i = 0 for atoms)."""

    w: np.ndarray
    a: np.ndarray
    v: np.ndarray

    def __post_init__(self) -> None:
        if not (self.w.shape == self.a.shape == self.v.shape) or self.w.ndim != 1:
            raise ValueError("w, a, v must be 1-d arrays of the same length")
        if np.any(self.w <= 0) or not np.isclose(self.w.sum(), 1.0) or np.any(self.v < 0):
            raise ValueError("weights must be positive and sum to one, variances non-negative")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        comp = rng.choice(len(self.w), size=size, p=self.w)
        return self.a[comp] + np.sqrt(self.v[comp]) * rng.standard_normal(size)

    def mean(self) -> float:
        return float(np.dot(self.w, self.a))


def atoms(weights, locations) -> Prior:
    """Finite mixture of point masses sum_i w_i delta_{theta_i}."""
    w = np.asarray(weights, dtype=float)
    a = np.asarray(locations, dtype=float)
    return Prior(w, a, np.zeros_like(a))


def gaussian(mean: float, var: float) -> Prior:
    """Single Gaussian prior N(mean, var)."""
    return Prior(np.ones(1), np.array([float(mean)]), np.array([float(var)]))


def _log_components(prior: Prior, t: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    """log(w_i H_i(t, x)) of shape x.shape + (n_components,)."""
    t = np.asarray(t, dtype=float)[..., None]
    x = np.asarray(x, dtype=float)[..., None]
    den = 1.0 + prior.v * t
    return np.log(prior.w) - 0.5 * np.log(den) + (prior.v * x**2 + 2.0 * prior.a * x - prior.a**2 * t) / (2.0 * den)


def log_H(prior: Prior, t, x) -> np.ndarray:
    """log H(t, x)."""
    return logsumexp(_log_components(prior, t, np.asarray(x, dtype=float)), axis=-1)


def post_mean(prior: Prior, t, x) -> np.ndarray:
    """Posterior mean m(t, x) = d/dx ln H(t, x) of the drift given X_t = x."""
    lc = _log_components(prior, t, np.asarray(x, dtype=float))
    pi = np.exp(lc - logsumexp(lc, axis=-1, keepdims=True))
    t = np.asarray(t, dtype=float)[..., None]
    x = np.asarray(x, dtype=float)[..., None]
    return np.sum(pi * (prior.v * x + prior.a) / (1.0 + prior.v * t), axis=-1)


def post_var(prior: Prior, t, x) -> np.ndarray:
    """Posterior variance of the drift given X_t = x (law of total variance over the mixture components)."""
    lc = _log_components(prior, t, np.asarray(x, dtype=float))
    pi = np.exp(lc - logsumexp(lc, axis=-1, keepdims=True))
    t = np.asarray(t, dtype=float)[..., None]
    x = np.asarray(x, dtype=float)[..., None]
    den = 1.0 + prior.v * t
    mu = (prior.v * x + prior.a) / den
    var = prior.v / den
    mean = np.sum(pi * mu, axis=-1)
    return np.sum(pi * (var + mu**2), axis=-1) - mean**2


def log_Lambda(q: Prior, a: Prior, t, x) -> np.ndarray:
    """log Lambda(t, x) = log H_alpha - log H_q."""
    return log_H(a, t, x) - log_H(q, t, x)


def Lambda(q: Prior, a: Prior, t, x) -> np.ndarray:
    return np.exp(log_Lambda(q, a, t, x))


def sigma(q: Prior, a: Prior, t, x) -> np.ndarray:
    """Local volatility sigma(t, x) = m_alpha(t, x) - m_q(t, x) (Proposition 3.8)."""
    return post_mean(a, t, x) - post_mean(q, t, x)


def solve_a_K(q: Prior, a: Prior, T: float, K_over_S0: float, x_span: float = 50.0) -> float | None:
    """Unique root a_K of Lambda(T, a_K) = K / S_0 (Corollary 3.6); None when no root exists in R."""
    target = np.log(K_over_S0)
    f = lambda x: float(log_Lambda(q, a, T, x)) - target
    lo, hi = -1.0, 1.0
    scale = np.sqrt(T) + 1.0
    while f(lo) > 0 and lo > -x_span * scale * 1e6:
        lo *= 2.0
    while f(hi) < 0 and hi < x_span * scale * 1e6:
        hi *= 2.0
    if f(lo) > 0 or f(hi) < 0:
        return None
    return float(brentq(f, lo, hi, xtol=1e-13, rtol=1e-14, maxiter=500))


def _tail(prior: Prior, T: float, a_K: float) -> float:
    """int_{a_K}^inf p(T, x) dx with p the density of X_T = theta T + B_T, theta ~ prior."""
    sd = np.sqrt(T + prior.v * T**2)
    return float(np.dot(prior.w, ndtr((prior.a * T - a_K) / sd)))


def limit_call_price(q: Prior, a: Prior, T: float, K: float, S0: float = 100.0) -> float:
    """Generalised Black-Scholes price of Corollary 3.6: S0 int_{a_K}^inf p_alpha - K int_{a_K}^inf p_q.

    If Lambda(T, .) does not cross K/S0 (K above its range -> price 0, below -> price S0 - K) the root is absent
    and the corresponding limit of the formula is used.
    """
    a_K = solve_a_K(q, a, T, K / S0)
    if a_K is None:
        return 0.0 if log_Lambda(q, a, T, 0.0) < np.log(K / S0) else max(S0 - K, 0.0)
    return S0 * _tail(a, T, a_K) - K * _tail(q, T, a_K)


# ----- Beta (classical Polya urn) family, Proposition 3.13 -----


def beta_family_limits(kappa: float, delta: float, T: float) -> dict[str, float]:
    """Limit parameters v = 1/(2 kappa T), m = delta/(kappa sqrt(T)), Sigma^2 = m^2 T/(1+vT) = 2 delta^2/(kappa(2 kappa+1))."""
    v = 1.0 / (2.0 * kappa * T)
    m = delta / (kappa * np.sqrt(T))
    return {"v": v, "m": m, "Sigma2": m**2 * T / (1.0 + v * T)}


def beta_family_priors(kappa: float, delta: float, T: float) -> tuple[Prior, Prior]:
    """Gaussian priors nu_q = N(0, v), nu_alpha = N(m, v) of Proposition 3.13."""
    lim = beta_family_limits(kappa, delta, T)
    return gaussian(0.0, lim["v"]), gaussian(lim["m"], lim["v"])


def bs_call(S0: float, K: float, total_vol: float) -> float:
    """Black-Scholes call with zero rate and total volatility Sigma = sigma sqrt(T)."""
    if total_vol <= 0:
        return max(S0 - K, 0.0)
    d1 = (np.log(S0 / K) + 0.5 * total_vol**2) / total_vol
    return float(S0 * ndtr(d1) - K * ndtr(d1 - total_vol))


def implied_total_vol(price: float, S0: float, K: float) -> float:
    """Black-Scholes implied total volatility Sigma = sigma sqrt(T) by Brent root finding; nan outside no-arbitrage bounds."""
    intrinsic = max(S0 - K, 0.0)
    if not intrinsic < price < S0:
        return float("nan")
    return float(brentq(lambda s: bs_call(S0, K, s) - price, 1e-10, 50.0, xtol=1e-14, rtol=1e-13, maxiter=500))



def posterior_components(prior: Prior, t, x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posterior of the drift given X_t = x as a Gaussian mixture: weights pi_i, means mu_i, variances s_i^2 (shape x.shape + (m,))."""
    x = np.asarray(x, dtype=float)
    lc = _log_components(prior, t, x)
    pi = np.exp(lc - logsumexp(lc, axis=-1, keepdims=True))
    tt = np.asarray(t, dtype=float)[..., None]
    den = 1.0 + prior.v * tt
    mu = (prior.v * x[..., None] + prior.a) / den
    return pi, mu, np.broadcast_to(prior.v / den, mu.shape)


def posterior_expectation(prior: Prior, t, x, f, n_nodes: int = 60) -> np.ndarray:
    """E[f(theta) | X_t = x] under the posterior Gaussian mixture, by Gauss-Hermite quadrature per component."""
    z, wz = np.polynomial.hermite_e.hermegauss(n_nodes)
    wz = wz / wz.sum()
    pi, mu, s2 = posterior_components(prior, t, x)
    theta = mu[..., None] + np.sqrt(s2)[..., None] * z
    return np.sum(pi[..., None] * wz * f(theta), axis=(-2, -1))
