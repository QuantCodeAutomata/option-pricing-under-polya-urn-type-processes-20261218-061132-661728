"""Unit tests of the smile approximation (Prop 3.16), ATM limit (Prop 3.17), Hausdorff recovery (Prop 2.14) and the
path-dependent claims of src/functional.py (Example 2.13, Corollary 3.22).  Nothing is written to results/."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import hypergeom, norm
from scipy.special import ndtri

from src import config
from src.functional import (
    continuous_lattice_barrier_price,
    discrete_lattice_barrier_price,
    lattice_barrier_index,
    tree_path_statistics,
)
from src.implied import bernstein_matrix, fit_mixing_measure, grid_points, recovered_measure
from src.limit_model import atoms, beta_family_priors, bs_call, gaussian, implied_total_vol, limit_call_price
from src.measures import BetaMeasure, DiscreteMeasure
from src.pricing import call_price_closed_form, terminal_law
from src.smile import (
    atm_total_vol,
    c_infinity_finite,
    c_infinity_gaussian,
    construction_priors,
    lognormal_mixture_quantile,
    lognormal_quantile,
    quantile_cell_levels,
    select_D,
    target_call_price,
    two_point_quantile,
)
from src.tree import build_tree, enumerate_paths, path_prices, path_probabilities, terminal_prices

S0 = config.S0
TOL = config.EXP3_FEASIBILITY_TOL


# ----- smile approximation (Proposition 3.16) -----


def test_quantile_functions_have_mean_one() -> None:
    laws = {
        "lognormal": (lognormal_quantile(0.3), ()),
        "two_point": (two_point_quantile(*config.EXP6_TWO_POINT_TARGET), (config.EXP6_TWO_POINT_TARGET[1][0],)),
        "mixture": (lognormal_mixture_quantile(config.EXP6_SKEW_WEIGHTS, config.EXP6_SKEW_MEANS, config.EXP6_SKEW_VOLS), ()),
    }
    for name, (quantile, jumps) in laws.items():
        assert target_call_price(quantile, 0.0, jumps) == pytest.approx(1.0, abs=1e-8), name


def test_lognormal_target_call_price_is_black_scholes() -> None:
    quantile = lognormal_quantile(0.3)
    for K in (0.7, 1.0, 1.3):
        assert target_call_price(quantile, K) == pytest.approx(bs_call(1.0, K, 0.3), abs=1e-9)


@pytest.mark.parametrize("m", [2, 4])
def test_cell_levels_properties(m: int) -> None:
    levels = quantile_cell_levels(lognormal_quantile(0.3), m)
    assert levels.shape == (2**m,)
    assert np.all(np.diff(levels) > 0)  # quantile function increasing
    assert levels.mean() == pytest.approx(1.0, abs=1e-10)  # mean preserved by cell averaging


def test_construction_priors_are_likelihood_ratio_ordered_with_unit_mass() -> None:
    levels = quantile_cell_levels(lognormal_quantile(0.3), 3)
    q, a = construction_priors(levels, 2.0)
    assert q.w.sum() == pytest.approx(1.0) and a.w.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(a.w / q.w, levels)
    np.testing.assert_allclose(q.a, a.a)
    assert np.all(np.diff(a.w / q.w) > 0)


def test_smile_sup_error_decreases_in_dyadic_level() -> None:
    """Lognormal target: sup_K |C_m(K) - target(K)| decreases from m = 2 to m = 5 (Proposition 3.16)."""
    T = config.EXP6_T_SMILE
    strikes = np.asarray(config.EXP6_STRIKES)[::3]
    quantile = lognormal_quantile(config.EXP6_LOGNORMAL_SIGMA)
    target = np.array([target_call_price(quantile, K) for K in strikes])
    errs = []
    for m in (2, 3, 4, 5):
        levels = quantile_cell_levels(quantile, m)
        D, _ = select_D(levels, T, m, config.EXP6_D_START, config.EXP6_D_MAX, 4000, config.SEED)
        q, a = construction_priors(levels, D)
        price = np.array([limit_call_price(q, a, T, K, config.EXP6_S0) for K in strikes])
        errs.append(float(np.abs(price - target).max()))
    assert errs[-1] < errs[0]
    assert errs[-1] < 0.01
    assert all(errs[i + 1] < errs[i] * 1.05 for i in range(len(errs) - 1))


def test_select_D_meets_criterion_or_cap() -> None:
    levels = quantile_cell_levels(lognormal_quantile(0.3), 3)
    D, gap = select_D(levels, 1.0, 3, 0.5, 1e4, 4000, 1)
    assert gap <= 2.0**-3 or D * 2 > 1e4


# ----- implied volatility and ATM limit (Proposition 3.17, exp6) -----


@pytest.mark.parametrize("total_vol", [0.05, 0.3, 1.0, 2.5])
@pytest.mark.parametrize("K", [0.8, 1.0, 1.25])
def test_implied_total_vol_inverts_black_scholes(total_vol: float, K: float) -> None:
    price = bs_call(1.0, K, total_vol)
    if price - max(1.0 - K, 0.0) < 1e-12:
        pytest.skip("price at numerical intrinsic value")
    assert implied_total_vol(price, 1.0, K) == pytest.approx(total_vol, rel=1e-6)


def test_implied_total_vol_outside_no_arbitrage_bounds_is_nan() -> None:
    assert np.isnan(implied_total_vol(0.05, 1.0, 0.8))  # below intrinsic 0.2
    assert np.isnan(implied_total_vol(1.0, 1.0, 1.1))  # not below S_0


def test_gaussian_pair_smile_is_flat() -> None:
    q, a = gaussian(0.0, config.EXP6_GAUSS_V), gaussian(config.EXP6_GAUSS_M, config.EXP6_GAUSS_V)
    ivs = [implied_total_vol(limit_call_price(q, a, 1.0, K, 1.0), 1.0, K) for K in config.EXP6_SMILE_STRIKE_IV]
    assert np.ptp(ivs) < 1e-6
    assert ivs[0] == pytest.approx(config.EXP6_GAUSS_M / np.sqrt(1.0 + config.EXP6_GAUSS_V), rel=1e-6)


def test_mixture_smile_is_not_flat() -> None:
    w = np.asarray(config.EXP6_MIXTURE_SMILE_W)
    w_a = np.asarray(config.EXP6_MIXTURE_SMILE_RATIO) * w
    q, a = atoms(w, config.EXP6_MIXTURE_SMILE_THETA), atoms(w_a / w_a.sum(), config.EXP6_MIXTURE_SMILE_THETA)
    ivs = [implied_total_vol(limit_call_price(q, a, 1.0, K, 1.0), 1.0, K) for K in config.EXP6_SMILE_STRIKE_IV]
    assert np.ptp(ivs) > 1e-3


def test_atm_total_vol_inverts_atm_price_relation() -> None:
    q, a = gaussian(0.0, 0.5), gaussian(1.0, 0.5)
    sig, price = atm_total_vol(q, a, 2.0)
    assert price == pytest.approx(2.0 * norm.cdf(sig / 2.0) - 1.0, abs=1e-12)
    assert price == pytest.approx(bs_call(1.0, 1.0, sig), abs=1e-12)


def test_gaussian_atm_total_vol_closed_form_and_limit() -> None:
    v, m = config.EXP6_GAUSS_V, config.EXP6_GAUSS_M
    limit = 2.0 * ndtri((1.0 + c_infinity_gaussian(v, m)) / 2.0)
    assert limit == pytest.approx(m / np.sqrt(v), rel=1e-12)
    q, a = gaussian(0.0, v), gaussian(m, v)
    gaps = []
    for T in (1.0, 10.0, 100.0):
        sig, _ = atm_total_vol(q, a, T)
        assert sig == pytest.approx(m * np.sqrt(T / (1.0 + v * T)), rel=1e-7)  # Sigma^2 = m^2 T / (1 + v T)
        gaps.append(abs(sig - limit))
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[2] < 0.02


def test_finite_support_atm_total_vol_converges_to_limit() -> None:
    w = np.asarray(config.EXP6_FINITE_W)
    w_a = np.asarray(config.EXP6_FINITE_RATIO) * w
    q, a = atoms(w, config.EXP6_FINITE_THETA), atoms(w_a / w_a.sum(), config.EXP6_FINITE_THETA)
    c_inf = c_infinity_finite(q, a)
    assert c_inf == pytest.approx(float(np.sum(w * np.maximum(w_a / w_a.sum() / w - 1.0, 0.0))))
    limit = 2.0 * ndtri((1.0 + c_inf) / 2.0)
    gaps, prices = [], []
    for T in (1.0, 5.0, 20.0, 100.0):
        sig, price = atm_total_vol(q, a, T)
        gaps.append(abs(sig - limit))
        prices.append(price)
    assert gaps[-1] < gaps[0]
    assert gaps[-1] < 0.02
    assert prices[-1] == pytest.approx(c_inf, abs=5e-3)
    assert all(p < c_inf + 1e-9 for p in prices)  # E (S_T - S_0)_+ increases to c_inf


# ----- truncated Hausdorff recovery (Proposition 2.14) -----


def test_bernstein_matrix_columns_are_binomial_pmfs() -> None:
    x = grid_points(11)
    B = bernstein_matrix(7, x)
    assert B.shape == (8, 11)
    np.testing.assert_allclose(B.sum(axis=0), 1.0, rtol=1e-12)
    assert np.all(B >= 0)
    np.testing.assert_allclose(grid_points(4), [0.125, 0.375, 0.625, 0.875])


@pytest.mark.parametrize("mu_q", [BetaMeasure(2.0, 2.0), DiscreteMeasure([0.4, 0.6], [0.5, 0.5])])
def test_hausdorff_recovery_positive_control(mu_q) -> None:
    """The terminal law of a de Finetti mixture is feasible and reproduced by the recovered mixing measure."""
    N = 12
    x = np.linspace(0.0, 1.0, 201)
    p = terminal_law(build_tree(mu_q, mu_q, N, S0))
    assert p.sum() == pytest.approx(1.0)
    fit = fit_mixing_measure(p, x, TOL)
    assert fit.feasible and fit.residual_max <= TOL
    assert fit.masses.sum() == pytest.approx(1.0) and np.all(fit.masses >= 0)
    rec = recovered_measure(fit, x)
    p_rec = terminal_law(build_tree(rec, rec, N, S0))
    np.testing.assert_allclose(p_rec, p, atol=1e-7)


def test_hausdorff_recovery_reproduces_tree_probabilities_and_prices() -> None:
    N = 10
    mu_q, mu_a = DiscreteMeasure([0.4, 0.6], [0.5, 0.5]), DiscreteMeasure([0.4, 0.6], [0.3, 0.7])
    tree = build_tree(mu_q, mu_a, N, S0)
    p, s = terminal_law(tree), terminal_prices(tree)
    x = np.linspace(0.0, 1.0, 201)
    fq, fa = fit_mixing_measure(p, x, TOL), fit_mixing_measure(s * p / S0, x, TOL)
    assert fq.feasible and fa.feasible
    rec = build_tree(recovered_measure(fq, x), recovered_measure(fa, x), N, S0)
    np.testing.assert_allclose(terminal_prices(rec), s, rtol=1e-6)
    r, w = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    mask = r + w <= N - 1
    np.testing.assert_allclose(rec.q[:N, :N][mask], tree.q[:N, :N][mask], atol=1e-5)
    np.testing.assert_allclose(rec.alpha[:N, :N][mask], tree.alpha[:N, :N][mask], atol=1e-5)


def test_non_extendable_exchangeable_laws_are_flagged_infeasible() -> None:
    """Negatively correlated exchangeable laws are not mixtures of i.i.d. Bernoulli laws (de Finetti, finite version)."""
    x = np.linspace(0.0, 1.0, 201)
    N = 10
    exactly_half = np.zeros(N + 1)
    exactly_half[N // 2] = 1.0
    hyper = hypergeom.pmf(np.arange(N + 1), 2 * N, N, N)  # N draws without replacement from N red + N white balls
    for p in (exactly_half, hyper):
        fit = fit_mixing_measure(p, x, TOL)
        assert not fit.feasible
        assert fit.residual_max > 1e-3
        assert fit.residual_l1 >= fit.residual_max


def test_hausdorff_infeasibility_threshold_matches_variance_bound() -> None:
    """Pairwise correlation of a mixture is >= 0, i.e. P(two ones) >= P(one)^2 in the exchangeable case N = 2."""
    x = np.linspace(0.0, 1.0, 101)
    mix = terminal_law(build_tree(BetaMeasure(1.0, 1.0), BetaMeasure(1.0, 1.0), 2, S0))
    assert fit_mixing_measure(mix, x, TOL).feasible
    anti = np.array([0.1, 0.8, 0.1])  # P(one 1 in two draws) = 0.8 > 1/2 is impossible for a mixture
    assert not fit_mixing_measure(anti, x, TOL).feasible


# ----- lattice barrier prices (Example 2.13, Corollary 3.22) -----


def brute_force_barrier_price(tree, barrier_b: int, payoff) -> float:
    eps = enumerate_paths(tree.depth)
    prob = path_probabilities(tree, eps)
    walk = np.cumsum(2 * eps.astype(int) - 1, axis=1)
    alive = walk.max(axis=1) < barrier_b
    return float(np.sum(prob * alive * payoff(path_prices(tree, eps))))


def small_beta_tree(n: int):
    return build_tree(BetaMeasure(3.0, 3.0), BetaMeasure(5.0, 2.0), n, S0)


def call(s: np.ndarray) -> np.ndarray:
    return np.maximum(s - 100.0, 0.0)


def itm_call(s: np.ndarray) -> np.ndarray:
    """Deep in-the-money call (strike 70): positive value on paths that stay below a low lattice barrier."""
    return np.maximum(s - 70.0, 0.0)


def digital(s: np.ndarray) -> np.ndarray:
    return (s > 100.0).astype(float)


@pytest.mark.parametrize("n", [6, 10, 14])
@pytest.mark.parametrize("b", [1, 2, 3, 5])
def test_discrete_lattice_barrier_matches_path_enumeration(n: int, b: int) -> None:
    tree = small_beta_tree(n)
    for payoff in (call, digital, lambda s: np.ones_like(s)):
        assert discrete_lattice_barrier_price(tree, b, payoff) == pytest.approx(brute_force_barrier_price(tree, b, payoff), abs=1e-9)


def test_discrete_lattice_barrier_limits() -> None:
    n = 12
    tree = small_beta_tree(n)
    european = call_price_closed_form(tree, 100.0)["price"]
    assert discrete_lattice_barrier_price(tree, n + 1, call) == pytest.approx(european, abs=1e-9)  # barrier never reached
    prices = [discrete_lattice_barrier_price(tree, b, call) for b in range(1, n + 2)]
    assert np.all(np.diff(prices) >= -1e-12)  # knock-out value increases with the barrier


def test_discrete_lattice_barrier_with_mixture_tree() -> None:
    n = 10
    tree = build_tree(DiscreteMeasure([0.4, 0.6], [0.5, 0.5]), DiscreteMeasure([0.4, 0.6], [0.3, 0.7]), n, S0)
    for b in (2, 4):
        assert discrete_lattice_barrier_price(tree, b, call) == pytest.approx(brute_force_barrier_price(tree, b, call), abs=1e-9)


def test_lattice_barrier_index_is_ceiling() -> None:
    assert lattice_barrier_index(0.25, 0.1) == 3
    assert lattice_barrier_index(1.0, 0.5) == 2
    assert lattice_barrier_index(0.05, 0.5) == 1
    assert lattice_barrier_index(2.0, np.sqrt(1.0 / 100.0)) == 20


@pytest.mark.parametrize("b", config.EXP7_ALIGNED_B)
def test_lattice_barrier_index_aligned_grid_is_exact(b: int) -> None:
    """n = T b^2 / beta^2 gives beta / h_n = b exactly (exp7 aligned barriers): no ceil rounding artefact."""
    beta = 1.0
    n = int(round(config.T_MATURITY * b**2 / beta**2))
    assert lattice_barrier_index(beta, np.sqrt(config.T_MATURITY / n)) == b


def test_continuous_lattice_barrier_large_barrier_gives_european_price() -> None:
    q, a = beta_family_priors(1.0, 1.0, 1.0)
    european = limit_call_price(q, a, 1.0, 100.0, S0)
    assert continuous_lattice_barrier_price(q, a, 1.0, S0, 12.0, call) == pytest.approx(european, abs=1e-6)
    assert continuous_lattice_barrier_price(q, a, 1.0, S0, 12.0, lambda s: np.ones_like(s)) == pytest.approx(1.0, abs=1e-6)


def test_continuous_lattice_barrier_monotone_and_below_european() -> None:
    q, a = beta_family_priors(1.0, 1.0, 1.0)
    european = limit_call_price(q, a, 1.0, 70.0, S0)
    prices = [continuous_lattice_barrier_price(q, a, 1.0, S0, beta, itm_call) for beta in (0.1, 0.3, 1.0, 3.0, 8.0)]
    assert all(0.0 <= p <= european + 1e-9 for p in prices)
    assert np.all(np.diff(prices) > 0)
    assert prices[0] < 0.3 * european


def test_discrete_lattice_barrier_converges_to_integral_3_18() -> None:
    """Tree knock-out price with b_n = ceil(beta / h_n) approaches the continuous formula as n grows (Corollary 3.22)."""
    kappa, delta, beta = 1.0, 1.0, 1.0
    q, a = beta_family_priors(kappa, delta, 1.0)
    target = continuous_lattice_barrier_price(q, a, 1.0, S0, beta, call)
    errs = []
    for n in (25, 100, 400):
        s = delta * np.sqrt(n)
        tree = build_tree(BetaMeasure(n * kappa, n * kappa), BetaMeasure(n * kappa + s, n * kappa - s), n, S0)
        b_n = lattice_barrier_index(beta, np.sqrt(1.0 / n))
        errs.append(abs(discrete_lattice_barrier_price(tree, b_n, call) - target))
    assert errs[-1] < errs[0]
    assert errs[-1] < 0.25


# ----- tree path statistics -----


def test_tree_path_statistics_consistency() -> None:
    n = 40
    tree = small_beta_tree(n)
    rng = np.random.default_rng(config.SEED)
    n_paths = 40_000
    st = tree_path_statistics(tree, n_paths, rng, 10_000)
    assert all(v.shape == (n_paths,) for v in st.values())

    def z_score(x: np.ndarray, target: float) -> float:
        return float((x.mean() - target) / (x.std(ddof=1) / np.sqrt(len(x))))

    assert abs(z_score(st["S_T"], S0)) < 4.0  # martingale
    assert abs(z_score(st["asian"], S0)) < 4.0  # average of martingale values
    assert np.all(st["max_S"] >= S0 - 1e-9)
    assert np.all(st["max_S"] >= st["S_T"] - 1e-9)
    assert np.all(st["max_S"] >= st["asian"] - 1e-9)
    assert np.all(st["max_walk"] >= -1) and np.all(st["max_walk"] <= n)
    # simulated European call price and knock-out probability agree with the closed forms (4 standard errors)
    pay = itm_call(st["S_T"])
    assert abs(z_score(pay, call_price_closed_form(tree, 70.0)["price"])) < 4.0
    for b in (8, 14):
        alive = (st["max_walk"] < b).astype(float)
        exact = discrete_lattice_barrier_price(tree, b, lambda s: np.ones_like(s))
        assert abs(z_score(alive, exact)) < 4.0
        exact_call = discrete_lattice_barrier_price(tree, b, itm_call)
        assert abs(z_score(pay * alive, exact_call)) < 4.0


def test_tree_path_statistics_chunking_preserves_size_and_support() -> None:
    tree = small_beta_tree(10)
    st = tree_path_statistics(tree, 2500, np.random.default_rng(3), 1000)
    assert all(len(v) == 2500 for v in st.values())
    node_prices = np.exp(tree.log_s[np.arange(11), 10 - np.arange(11)])
    assert np.all(np.isin(np.round(st["S_T"], 9), np.round(node_prices, 9)))
