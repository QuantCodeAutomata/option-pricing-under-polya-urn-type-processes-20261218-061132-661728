"""Unit tests of the continuous-time scaling limit (src/limit_model.py, src/simulation.py, exp4/exp5 helpers).

Paper references: Corollary 3.6 (limit call price), Propositions 3.8, 3.10, 3.11, 3.13, 3.14, Section 3.4.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from exp import exp4, exp5
from src import config
from src.limit_model import (
    Lambda,
    Prior,
    atoms,
    beta_family_limits,
    beta_family_priors,
    bs_call,
    gaussian,
    limit_call_price,
    log_H,
    log_Lambda,
    post_mean,
    post_var,
    posterior_expectation,
    sigma,
    solve_a_K,
)
from src.simulation import invert_lambda, simulate_x, stock_paths, time_grid
from src.tree import build_tree

S0 = config.S0
STRIKES = (90.0, 100.0, 110.0)
GH_NODES, GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(80)
GH_WEIGHTS = GH_WEIGHTS / GH_WEIGHTS.sum()


def mixture_pair(theta: tuple, w_q: tuple, ratio: tuple) -> tuple[Prior, Prior]:
    w_a = np.asarray(ratio) * np.asarray(w_q)
    return atoms(w_q, theta), atoms(w_a / w_a.sum(), theta)


def expect_under_q(q: Prior, t: float, f) -> float:
    """E^Q[f(X_t)] with X_t ~ sum_i w_i N(a_i t, t + v_i t^2) by Gauss-Hermite quadrature."""
    total = 0.0
    for wi, ai, vi in zip(q.w, q.a, q.v):
        x = ai * t + np.sqrt(t + vi * t**2) * GH_NODES
        total += wi * float(np.dot(GH_WEIGHTS, f(x)))
    return total


def case(name_part: str) -> dict:
    return next(c for c in exp4.families() if name_part in c["name"])


# ----- Beta family (Proposition 3.13) -----


@pytest.mark.parametrize("kappa", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("delta", [0.5, 1.0])
@pytest.mark.parametrize("T", [0.5, 1.0, 3.0])
def test_beta_family_total_variance(kappa: float, delta: float, T: float) -> None:
    lim = beta_family_limits(kappa, delta, T)
    expected = 2.0 * delta**2 / (kappa * (2.0 * kappa + 1.0))
    assert lim["Sigma2"] == pytest.approx(expected, rel=1e-12)
    assert lim["v"] == pytest.approx(1.0 / (2.0 * kappa * T))
    assert lim["m"] == pytest.approx(delta / (kappa * np.sqrt(T)))


@pytest.mark.parametrize("kappa", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("delta", [0.5, 1.0])
def test_beta_family_limit_price_is_black_scholes(kappa: float, delta: float) -> None:
    T = 1.0
    q, a = beta_family_priors(kappa, delta, T)
    total_vol = np.sqrt(2.0 * delta**2 / (kappa * (2.0 * kappa + 1.0)))
    for K in (80.0, 90.0, 100.0, 110.0, 120.0):
        assert limit_call_price(q, a, T, K, S0) == pytest.approx(bs_call(S0, K, total_vol), abs=1e-8)


def test_beta_family_total_variance_independent_of_maturity() -> None:
    q1, a1 = beta_family_priors(1.0, 1.0, 1.0)
    q4, a4 = beta_family_priors(1.0, 1.0, 4.0)
    for K in STRIKES:
        assert limit_call_price(q1, a1, 1.0, K) == pytest.approx(limit_call_price(q4, a4, 4.0, K), abs=1e-8)


# ----- Gaussian pair: Lambda, sigma, martingale -----


V_G, M_G = 0.5, 1.0


def gaussian_pair() -> tuple[Prior, Prior]:
    return gaussian(0.0, V_G), gaussian(M_G, V_G)


def test_lambda_closed_form_gaussian_pair() -> None:
    q, a = gaussian_pair()
    t = np.linspace(0.0, 20.0, 41)[None, :]
    x = np.linspace(-6.0, 6.0, 13)[:, None]
    expected = np.exp(M_G * x / (1.0 + V_G * t) - M_G**2 * t / (2.0 * (1.0 + V_G * t)))
    np.testing.assert_allclose(Lambda(q, a, t, x), expected, rtol=1e-10)
    assert float(Lambda(q, a, 0.0, np.array(0.0))) == pytest.approx(1.0, rel=1e-12)  # S_0 = S_0 Lambda(0, 0)


def test_gaussian_pair_sigma_is_deterministic_and_decreasing() -> None:
    q, a = gaussian_pair()
    t = np.linspace(0.0, 30.0, 301)
    x = np.linspace(-5.0, 5.0, 9)[:, None]
    sig = sigma(q, a, t[None, :], x)
    np.testing.assert_allclose(sig, (M_G / (1.0 + V_G * t))[None, :] * np.ones_like(x), rtol=1e-10)
    assert np.all(np.diff(sig[0]) < 0)
    assert np.ptp(sig, axis=0).max() < 1e-10
    np.testing.assert_allclose(post_var(q, t[None, :], x), V_G / (1.0 + V_G * t)[None, :] * np.ones_like(x), rtol=1e-10)


@pytest.mark.parametrize("t", [0.25, 1.0, 5.0])
def test_lambda_has_unit_q_expectation_gaussian(t: float) -> None:
    q, a = gaussian_pair()
    assert expect_under_q(q, t, lambda x: Lambda(q, a, t, x)) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("t", [0.1, 1.0, 4.0])
def test_lambda_has_unit_q_expectation_mixtures(t: float) -> None:
    q, a = mixture_pair(config.EXP5_MIX_THETA, config.EXP5_MIX_W_Q, config.EXP5_MIX_RATIO)
    assert expect_under_q(q, t, lambda x: Lambda(q, a, t, x)) == pytest.approx(1.0, abs=1e-9)
    q2, a2 = atoms([1.0], [0.0]), gaussian(0.5, 1.0)  # Takaoka contrast case
    assert expect_under_q(q2, t, lambda x: Lambda(q2, a2, t, x)) == pytest.approx(1.0, abs=1e-9)


def test_stock_price_martingale_by_monte_carlo() -> None:
    """E^Q[S_t] = S_0 at several times, z-score within 4 standard errors, for the Gaussian and mixture pairs."""
    rng = np.random.default_rng(config.SEED)
    for q, a in (gaussian_pair(), mixture_pair(config.EXP5_MIX_THETA, config.EXP5_MIX_W_Q, config.EXP5_MIX_RATIO)):
        t = time_grid(1.0, 40)
        _, X = simulate_x(q, 1.0, 40, 40_000, rng)
        S = stock_paths(q, a, t, X, S0)
        for i in (10, 20, 40):
            z = (S[:, i].mean() - S0) / (S[:, i].std(ddof=1) / np.sqrt(S.shape[0]))
            assert abs(z) < 4.0


def test_exp5_dynamics_checks_on_small_sample() -> None:
    rng = np.random.default_rng(1)
    q, a = gaussian_pair()
    out = exp5.dynamics_checks("gaussian", q, a, 20_000, 100, rng)
    for key, val in out.items():
        if key.startswith("z_t="):
            assert abs(val) < 4.0
    assert out["qv_over_int_sigma2"] == pytest.approx(1.0, abs=0.05)
    assert out["max_abs_sigma_vs_dlogLambda_dx"] < 1e-6


# ----- posterior mean, volatility, market price of risk (Propositions 3.8, 3.10) -----


def fd(f, x: np.ndarray, h: float = 1e-5) -> np.ndarray:
    return (f(x + h) - f(x - h)) / (2.0 * h)


def test_post_mean_is_derivative_of_log_H() -> None:
    x = np.linspace(-3.0, 3.0, 13)
    for pr in (gaussian(0.3, 0.7), atoms([0.2, 0.8], [-1.0, 1.0]), Prior(np.array([0.4, 0.6]), np.array([0.0, 1.0]), np.array([0.2, 0.5]))):
        for t in (0.0, 0.7, 3.0):
            np.testing.assert_allclose(post_mean(pr, t, x), fd(lambda y: log_H(pr, t, y), x), atol=1e-7)


def test_post_mean_gaussian_conjugate_formula() -> None:
    pr = gaussian(0.5, 0.3)
    t, x = 2.0, np.array([-1.0, 0.4, 2.0])
    np.testing.assert_allclose(post_mean(pr, t, x), (0.5 + 0.3 * x) / (1.0 + 0.3 * t), rtol=1e-12)


def test_volatility_is_difference_of_posterior_means() -> None:
    q, a = mixture_pair(config.EXP5_MIX_THETA, config.EXP5_MIX_W_Q, config.EXP5_MIX_RATIO)
    t, x = 0.8, np.linspace(-3.0, 3.0, 13)
    sig = sigma(q, a, t, x)
    np.testing.assert_allclose(sig, post_mean(a, t, x) - post_mean(q, t, x), rtol=1e-12)
    np.testing.assert_allclose(sig, fd(lambda y: log_Lambda(q, a, t, y), x), atol=1e-7)
    assert np.all(sig > 0)  # likelihood-ratio ordering


def test_market_price_of_risk_is_m_P_minus_m_q() -> None:
    """lambda = m_P - m_q = d_x log(H_P / H_q) (Proposition 3.10)."""
    q = gaussian(0.0, config.EXP5_V)
    phys = gaussian(config.EXP5_PHYS_MEAN, config.EXP5_PHYS_VAR)
    t, x = 1.3, np.linspace(-2.0, 2.0, 9)
    lam = post_mean(phys, t, x) - post_mean(q, t, x)
    lam_fd = fd(lambda y: log_H(phys, t, y) - log_H(q, t, y), x)
    np.testing.assert_allclose(lam, lam_fd, atol=1e-7)
    expected = (config.EXP5_PHYS_MEAN + config.EXP5_PHYS_VAR * x) / (1 + config.EXP5_PHYS_VAR * t) - config.EXP5_V * x / (1 + config.EXP5_V * t)
    np.testing.assert_allclose(lam, expected, rtol=1e-10)

    pm = atoms([0.2, 0.3, 0.5], list(config.EXP5_MIX_THETA))
    qm = atoms(config.EXP5_MIX_W_Q, config.EXP5_MIX_THETA)
    lam_m = post_mean(pm, t, x) - post_mean(qm, t, x)
    np.testing.assert_allclose(lam_m, fd(lambda y: log_H(pm, t, y) - log_H(qm, t, y), x), atol=1e-7)


def test_girsanov_density_has_unit_p_expectation() -> None:
    """E^P[dQ/dP] = 1 with dQ/dP = H_q(T, X_T) / H_P(T, X_T), X_T ~ P-mixture."""
    q = gaussian(0.0, config.EXP5_V)
    phys = gaussian(config.EXP5_PHYS_MEAN, config.EXP5_PHYS_VAR)
    T = 1.0
    val = expect_under_q(phys, T, lambda x: np.exp(log_H(q, T, x) - log_H(phys, T, x)))
    assert val == pytest.approx(1.0, abs=1e-9)


def test_posterior_expectation_and_learning_identities() -> None:
    """S_t / S_0 = E^Q[g(theta) | F_t] with g = d nu_alpha / d nu_q (Proposition 3.11); posterior moments via quadrature."""
    for q, a in (gaussian_pair(), mixture_pair(config.EXP5_MIX_THETA, config.EXP5_MIX_W_Q, config.EXP5_MIX_RATIO)):
        g = exp5.g_function(q, a)
        x = np.linspace(-3.0, 3.0, 7)
        t = 1.5
        np.testing.assert_allclose(Lambda(q, a, t, x), posterior_expectation(q, t, x, g), rtol=1e-9)
        np.testing.assert_allclose(posterior_expectation(q, t, x, lambda th: th), post_mean(q, t, x), atol=1e-10)
        cov = posterior_expectation(q, t, x, lambda th: th * g(th)) - post_mean(q, t, x) * posterior_expectation(q, t, x, g)
        np.testing.assert_allclose(sigma(q, a, t, x), cov / Lambda(q, a, t, x), rtol=1e-8)


def test_invert_lambda_is_inverse() -> None:
    q, a = mixture_pair(config.EXP5_MIX_THETA, config.EXP5_MIX_W_Q, config.EXP5_MIX_RATIO)
    ratio = a.w / q.w
    levels = np.linspace(ratio.min() * 1.05, ratio.max() * 0.95, 9)
    psi = invert_lambda(q, a, 0.7, levels)
    np.testing.assert_allclose(Lambda(q, a, 0.7, psi), levels, rtol=1e-9)
    assert np.all(np.diff(psi) > 0)  # Lambda increasing in x


# ----- limiting call price (Corollary 3.6) -----


def test_solve_a_K_is_root() -> None:
    q, a = mixture_pair(config.EXP4_MIX_THETA, config.EXP4_MIX_W_Q, config.EXP4_MIX_RATIO)
    for K in (90.0, 100.0, 105.0):
        aK = solve_a_K(q, a, 1.0, K / S0)
        assert aK is not None
        assert float(Lambda(q, a, 1.0, aK)) == pytest.approx(K / S0, rel=1e-10)
    assert solve_a_K(q, a, 1.0, 5.0) is None  # above sup Lambda = max w'_i / w_i


@pytest.mark.parametrize("T", [0.5, 1.0, 2.5])
def test_limit_price_reduces_to_black_scholes_for_two_atoms(T: float) -> None:
    th0, sg = config.EXP4_BS_THETA0, config.EXP4_BS_SIGMA
    q, a = atoms([1.0], [th0]), atoms([1.0], [th0 + sg])
    for K in (80.0, 95.0, 100.0, 120.0):
        assert limit_call_price(q, a, T, K, S0) == pytest.approx(bs_call(S0, K, sg * np.sqrt(T)), abs=1e-9)


def test_limit_price_matches_quadrature_for_all_families() -> None:
    for c in exp4.families():
        for K in STRIKES:
            assert limit_call_price(c["q"], c["a"], 1.0, K, S0) == pytest.approx(exp4.quadrature_call(c["q"], c["a"], K), abs=1e-7), c["name"]


def test_limit_price_basic_no_arbitrage_properties() -> None:
    q, a = mixture_pair(config.EXP4_MIX_THETA, config.EXP4_MIX_W_Q, config.EXP4_MIX_RATIO)
    strikes = np.linspace(60.0, 140.0, 17)
    prices = np.array([limit_call_price(q, a, 1.0, K, S0) for K in strikes])
    assert np.all(prices >= np.maximum(S0 - strikes, 0.0) - 1e-10)
    assert np.all(prices <= S0 + 1e-10)
    assert np.all(np.diff(prices) < 0)  # decreasing in K
    assert np.all(np.diff(prices, 2) > -1e-9)  # convex in K
    assert limit_call_price(q, a, 1.0, 1e4, S0) == 0.0  # above sup of S_0 Lambda: root absent


def test_limit_price_with_zero_strike_limit() -> None:
    q, a = mixture_pair(config.EXP4_MIX_THETA, config.EXP4_MIX_W_Q, config.EXP4_MIX_RATIO)
    assert limit_call_price(q, a, 1.0, 1e-3, S0) == pytest.approx(S0 - 1e-3, abs=1e-6)  # martingale: E S_T = S_0


# ----- tree -> limit (Section 3.4) -----


def tree_errors(c: dict, n: int, strikes: tuple = STRIKES) -> np.ndarray:
    mu_q, mu_a = c["build"](n)
    tree = build_tree(mu_q, mu_a, n, S0)
    cf, bi = exp4.tree_prices(tree, strikes)
    np.testing.assert_allclose(cf, bi, atol=1e-8)  # Theorem 2.9 vs backward induction
    lim = np.array([limit_call_price(c["q"], c["a"], 1.0, K, S0) for K in strikes])
    return np.abs(cf - lim)


@pytest.mark.parametrize("name", ["Beta(kappa=1.0,delta=1.0)", "Beta(kappa=2.0,delta=0.5)", "FiniteMixture", "Takaoka", "BS("])
def test_tree_call_price_converges_to_limit(name: str) -> None:
    c = case(name)
    coarse, fine = tree_errors(c, 25), tree_errors(c, 400)
    assert fine.max() < coarse.max()
    assert fine.mean() < coarse.mean()
    assert fine.max() < 0.06


def test_tree_error_decreases_along_n_sequence() -> None:
    c = case("FiniteMixture")
    errs = [tree_errors(c, n).max() for n in (25, 100, 400)]
    assert errs[0] > errs[1] > errs[2]


def test_beta_tree_prices_approach_black_scholes() -> None:
    c = case("Beta(kappa=1.0,delta=1.0)")
    tot_vol = np.sqrt(2.0 * 1.0 / (1.0 * 3.0))
    mu_q, mu_a = c["build"](400)
    tree = build_tree(mu_q, mu_a, 400, S0)
    cf, _ = exp4.tree_prices(tree, STRIKES)
    bs = np.array([bs_call(S0, K, tot_vol) for K in STRIKES])
    assert np.abs(cf - bs).max() < 0.06


def test_black_scholes_special_case_tree_is_crr_like() -> None:
    """For nu_q = delta_{th0}, nu_alpha = delta_{th0+sigma} the tree is a one-factor binomial tree: i.i.d. q = xi_n."""
    c = case("BS(")
    n = 50
    mu_q, mu_a = c["build"](n)
    tree = build_tree(mu_q, mu_a, n, S0)
    assert np.allclose(tree.q[: n - 1, : n - 1], mu_q.atoms[0])
    assert np.allclose(tree.alpha[: n - 1, : n - 1], mu_a.atoms[0])


def test_takaoka_case_limit_and_tree() -> None:
    """mu_q = delta_{1/2}: q = 1/2 everywhere and S_T/S_0 -> sum_i w'_i exp(theta'_i X_T - theta'_i^2 T/2) with X_T ~ N(0, T)."""
    c = case("Takaoka")
    n = 400
    mu_q, mu_a = c["build"](n)
    tree = build_tree(mu_q, mu_a, n, S0)
    assert np.allclose(tree.q[: n - 1, : n - 1], 0.5)
    th, w = np.asarray(config.EXP4_TAK_THETA), np.asarray(config.EXP4_TAK_W)
    x = np.linspace(-1.5, 1.5, 7)
    lam_direct = (w * np.exp(th * x[:, None] - 0.5 * th**2)).sum(axis=1)
    np.testing.assert_allclose(Lambda(c["q"], c["a"], 1.0, x), lam_direct, rtol=1e-12)
    xs = np.linspace(-10.0, 10.0, 200_001)  # E^Q[(S0 Lambda(T, X_T) - K)_+] with X_T ~ N(0, T), dense Riemann sum
    lam = (w * np.exp(th * xs[:, None] - 0.5 * th**2)).sum(axis=1)
    for K in STRIKES:
        direct = float(np.sum(np.maximum(S0 * lam - K, 0.0) * norm.pdf(xs)) * (xs[1] - xs[0]))
        assert limit_call_price(c["q"], c["a"], 1.0, K, S0) == pytest.approx(direct, abs=1e-6)
    err = exp4.prop33_error(tree, c["q"], c["a"], n)
    assert err["prop33_nodes"] > 0
    assert err["prop33_sup_rel_err"] < 0.1


def test_prop33_node_prices_converge() -> None:
    c = case("FiniteMixture")
    errs = []
    for n in (25, 400):
        mu_q, mu_a = c["build"](n)
        errs.append(exp4.prop33_error(build_tree(mu_q, mu_a, n, S0), c["q"], c["a"], n)["prop33_sup_rel_err"])
    assert errs[1] < errs[0]
    assert errs[1] < 0.05
