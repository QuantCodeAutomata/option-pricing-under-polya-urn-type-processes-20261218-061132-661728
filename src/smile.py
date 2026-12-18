"""Smile approximation (paper Proposition 3.16) and long-maturity ATM implied volatility (Proposition 3.17)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from src.limit_model import Prior, atoms, limit_call_price, log_Lambda


def quantile_cell_levels(quantile: Callable[[float], float], m: int, breakpoints: tuple[float, ...] = ()) -> np.ndarray:
    """Levels l_i^(m) = 2^m int over the i-th dyadic cell of the quantile function G_rho (proof of Proposition 3.16).

    ``breakpoints`` are quantile levels u where G_rho jumps (atoms of rho); they are passed to the quadrature.
    """
    edges = np.arange(2**m + 1) / 2**m
    levels = np.empty(2**m)
    for i in range(2**m):
        pts = [b for b in breakpoints if edges[i] < b < edges[i + 1]]
        levels[i] = 2**m * quad(quantile, edges[i], edges[i + 1], points=pts or None, epsabs=1e-13, epsrel=1e-13, limit=200)[0]
    return levels


def construction_priors(levels: np.ndarray, D: float) -> tuple[Prior, Prior]:
    """nu_q = sum 2^-m delta_{iD}, nu_alpha = sum 2^-m l_i delta_{iD}, i = 1..2^m (Proposition 3.16)."""
    n = len(levels)
    theta = D * np.arange(1, n + 1)
    return atoms(np.full(n, 1.0 / n), theta), atoms(levels / n, theta)


def lambda_gap(levels: np.ndarray, D: float, T: float, n_draws: int, rng: np.random.Generator) -> float:
    """Monte Carlo estimate of E|Lambda(T, X_T) - L_m| with X_T = J D T + sqrt(T) Z, L_m = l_J, J uniform on the cells."""
    q, a = construction_priors(levels, D)
    J = rng.integers(0, len(levels), n_draws)
    X = q.a[J] * T + np.sqrt(T) * rng.standard_normal(n_draws)
    return float(np.mean(np.abs(np.exp(log_Lambda(q, a, T, X)) - levels[J])))


def select_D(levels: np.ndarray, T: float, m: int, d_start: float, d_max: float, n_draws: int, seed: int) -> tuple[float, float]:
    """Smallest D in d_start * 2^k with E|Lambda - L_m| <= 2^-m (common random numbers across candidates)."""
    D = d_start
    while True:
        gap = lambda_gap(levels, D, T, n_draws, np.random.default_rng(seed))
        if gap <= 2.0**-m or D * 2 > d_max:
            return D, gap
        D *= 2.0


def target_call_price(quantile: Callable[[float], float], K: float, breakpoints: tuple[float, ...] = ()) -> float:
    """int (l - K)_+ rho(dl) = int_0^1 (G_rho(u) - K)_+ du."""
    return quad(lambda u: max(quantile(u) - K, 0.0), 0.0, 1.0, points=list(breakpoints) or None, epsabs=1e-13, epsrel=1e-13, limit=400)[0]


def lognormal_quantile(sigma: float) -> Callable[[float], float]:
    """Quantile function of the mean-one lognormal law exp(sigma Z - sigma^2/2)."""
    return lambda u: float(np.exp(sigma * ndtri(u) - 0.5 * sigma**2))


def lognormal_mixture_quantile(weights: tuple, means: tuple, vols: tuple) -> Callable[[float], float]:
    """Quantile function of a mixture of lognormals with the given component means (E = mean_i) and log-vols."""
    w, mu, s = map(np.asarray, (weights, means, vols))
    cdf = lambda x: float(np.sum(w * ndtr((np.log(x) - np.log(mu) + 0.5 * s**2) / s)))
    return lambda u: float(brentq(lambda x: cdf(x) - u, 1e-12, 1e6, xtol=1e-14, rtol=1e-13))


def two_point_quantile(values: tuple, probs: tuple) -> Callable[[float], float]:
    """Quantile function of a two-point law; values must be increasing."""
    c = float(probs[0])
    return lambda u: float(values[0] if u <= c else values[1])


def atm_total_vol(q: Prior, a: Prior, T: float) -> tuple[float, float]:
    """Implied ATM total volatility Sigma_ATM(T) from E^Q[(S_T - S_0)_+] = S_0 (2 Phi(Sigma/2) - 1) (Proposition 3.17), and the price / S_0."""
    price = limit_call_price(q, a, T, 1.0, 1.0)
    return float(2.0 * ndtri((1.0 + price) / 2.0)), price


def c_infinity_finite(q: Prior, a: Prior) -> float:
    """c_inf = E^Q[(g(theta) - 1)_+] for priors on common atoms, g = w'_i / w_i."""
    g = a.w / q.w
    return float(np.sum(q.w * np.maximum(g - 1.0, 0.0)))


def c_infinity_gaussian(v: float, m: float) -> float:
    """c_inf = 2 Phi(s/2) - 1 with s = m / sqrt(v): g(theta) = exp(m theta / v - m^2/(2v)) is lognormal with log-sd s."""
    return float(2.0 * ndtr(0.5 * m / np.sqrt(v)) - 1.0)
