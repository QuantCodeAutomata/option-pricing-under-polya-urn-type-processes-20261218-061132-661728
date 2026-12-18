"""Unit tests of src/measures.py, src/tree.py and src/pricing.py (paper Section 2)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.special import comb

from src.measures import BetaMeasure, BetaMixtureMeasure, DensityMeasure, DiscreteMeasure, Measure
from src.pricing import (
    call_price_closed_form,
    call_price_direct,
    general_price,
    knockout_phi,
    likelihood_ratio_check,
    path_count,
    reflection_count,
    separation_prices,
    terminal_law,
)
from src.tree import (
    Tree,
    backward_induction,
    build_tree,
    enumerate_paths,
    lattice_residuals,
    path_independence_residuals,
    path_prices,
    path_probabilities,
    terminal_nodes,
    terminal_prices,
)

TOL = 1e-9
S0 = 100.0


def beta_pair() -> tuple[Measure, Measure]:
    return BetaMeasure(2.0, 2.0), BetaMeasure(4.0, 2.0)


def two_point_pair() -> tuple[Measure, Measure]:
    atoms = np.array([0.4, 0.6])
    return DiscreteMeasure(atoms, [0.5, 0.5]), DiscreteMeasure(atoms, [0.3, 0.7])


def three_point_pair() -> tuple[Measure, Measure]:
    atoms = np.array([0.3, 0.5, 0.7])
    w = np.array([0.3, 0.4, 0.3])
    wp = w * np.array([0.5, 1.0, 1.5])
    return DiscreteMeasure(atoms, w), DiscreteMeasure(atoms, wp / wp.sum())


PAIRS = {"beta": beta_pair, "two_point": two_point_pair, "three_point": three_point_pair}


@pytest.fixture(params=sorted(PAIRS))
def pair(request: pytest.FixtureRequest) -> tuple[Measure, Measure]:
    return PAIRS[request.param]()


def make_tree(pair: tuple[Measure, Measure], depth: int, r0: int = 0, w0: int = 0) -> Tree:
    return build_tree(pair[0], pair[1], depth, S0, r0, w0)


def nodes(tree: Tree, extra: int = 1):
    """All lattice nodes (r, w) with r + w <= n_max - extra."""
    n = tree.n_max
    return [(r, t - r) for t in range(n - extra + 1) for r in range(t + 1)]


# ----- measures -----


@pytest.mark.parametrize("a,b", [(1.0, 1.0), (2.0, 2.0), (3.0, 1.0), (0.7, 2.5)])
def test_beta_moment_ratio_is_classical_polya_urn(a: float, b: float) -> None:
    tree = build_tree(BetaMeasure(a, b), BetaMeasure(a + 2.0, b), 15, S0)
    for r, w in nodes(tree):
        assert tree.q[r, w] == pytest.approx((r + a) / (r + w + a + b), abs=TOL, rel=0)
        assert tree.qbar[r, w] == pytest.approx((w + b) / (r + w + a + b), abs=TOL, rel=0)
        assert tree.alpha[r, w] == pytest.approx((r + a + 2.0) / (r + w + a + b + 2.0), abs=TOL, rel=0)


def test_beta_moment_equals_beta_function_ratio() -> None:
    from scipy.special import beta as beta_fn

    mu = BetaMeasure(2.5, 1.5)
    assert mu.moment(3, 4) == pytest.approx(beta_fn(5.5, 5.5) / beta_fn(2.5, 1.5), rel=1e-12)
    assert mu.moment(0, 0) == pytest.approx(1.0, abs=1e-14)


def test_two_point_discrete_moment_ratios() -> None:
    atoms, w = np.array([0.4, 0.6]), np.array([0.3, 0.7])
    mu = DiscreteMeasure(atoms, w)
    tree = build_tree(mu, mu, 6, S0)
    for r, w_ in nodes(tree):
        num = np.sum(w * atoms ** (r + 1) * (1 - atoms) ** w_)
        den = np.sum(w * atoms**r * (1 - atoms) ** w_)
        assert tree.q[r, w_] == pytest.approx(num / den, abs=TOL, rel=0)
    assert mu.moment(0, 0) == pytest.approx(1.0)
    # equal measures: alpha = q, hence u = d = 1 and the price is constant
    assert np.allclose(tree.u[:7, :7], 1.0, atol=TOL)
    assert np.allclose(terminal_prices(tree), S0, atol=1e-7)


def test_measure_posterior_is_conditioning_on_urn_state(pair: tuple[Measure, Measure]) -> None:
    mu = pair[0]
    post = mu.posterior(3, 2)
    for r, w in [(0, 0), (2, 1), (4, 3)]:
        assert post.moment(r, w) == pytest.approx(mu.moment(r + 3, w + 2) / mu.moment(3, 2), rel=1e-11)


def test_beta_mixture_and_density_agree_with_beta() -> None:
    mix = BetaMixtureMeasure([0.4, 0.6], [2.0, 3.0], [1.0, 2.0])
    r, w = np.array([0, 2, 5]), np.array([1, 3, 0])
    expected = 0.4 * BetaMeasure(2.0, 1.0).moment(r, w) + 0.6 * BetaMeasure(3.0, 2.0).moment(r, w)
    assert np.allclose(mix.moment(r, w), expected, rtol=1e-12)
    dens = DensityMeasure(lambda x: 6.0 * x * (1.0 - x))  # Beta(2,2)
    assert dens.moment(3, 2) == pytest.approx(BetaMeasure(2.0, 2.0).moment(3, 2), rel=1e-9)
    assert BetaMeasure(2.0, 2.0).expect(lambda x: x) == pytest.approx(0.5, abs=1e-12)
    assert mix.expect(lambda x: np.ones_like(x)) == pytest.approx(1.0, abs=1e-12)


def test_measure_sampling_matches_mean() -> None:
    rng = np.random.default_rng(1)
    for mu, mean in [(BetaMeasure(4.0, 2.0), 4.0 / 6.0), (DiscreteMeasure([0.4, 0.6], [0.3, 0.7]), 0.4 * 0.3 + 0.6 * 0.7)]:
        x = mu.sample(rng, 200_000)
        assert abs(x.mean() - mean) < 4 * x.std() / np.sqrt(x.size)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: BetaMeasure(0.0, 1.0),
        lambda: BetaMeasure(1.0, -1.0),
        lambda: DiscreteMeasure([0.4, 0.6], [0.5]),
        lambda: DiscreteMeasure([0.4, 1.6], [0.5, 0.5]),
        lambda: DiscreteMeasure([0.4, 0.6], [0.5, 0.6]),
        lambda: DiscreteMeasure([0.4, 0.6], [-0.1, 1.1]),
        lambda: BetaMixtureMeasure([0.5, 0.6], [1.0, 1.0], [1.0, 1.0]),
        lambda: BetaMixtureMeasure([0.5, 0.5], [1.0], [1.0, 1.0]),
    ],
)
def test_invalid_measures_raise(factory) -> None:
    with pytest.raises(ValueError):
        factory()


def test_abstract_measure_not_implemented() -> None:
    with pytest.raises(NotImplementedError):
        Measure().log_moment(0, 0)
    with pytest.raises(NotImplementedError):
        DensityMeasure(lambda x: 1.0).sample(np.random.default_rng(0), 3)


# ----- tree structure -----


def test_u_gt_1_gt_d_and_alpha_gt_q_for_likelihood_ratio_order(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 20)
    res = lattice_residuals(tree)
    assert res["min_alpha_minus_q"] > 0
    assert res["max_u_minus_1_min"] > 0
    assert res["max_d"] < 1
    assert 0 < res["min_q"] and res["max_q"] < 1
    for r, w in nodes(tree):
        assert tree.u[r, w] > 1 > tree.d[r, w] > 0
        assert tree.alpha[r, w] > tree.q[r, w]


def test_u_d_definition_and_one_step_identities(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 12, 2, 1)
    for r, w in nodes(tree):
        q, a = tree.q[r, w], tree.alpha[r, w]
        assert tree.u[r, w] == pytest.approx(a / q, rel=1e-12)
        assert tree.d[r, w] == pytest.approx((1 - a) / (1 - q), rel=1e-10)
        assert q + tree.qbar[r, w] == pytest.approx(1.0, abs=TOL)
        assert a + tree.alphabar[r, w] == pytest.approx(1.0, abs=TOL)
        assert q * (tree.u[r, w] - tree.d[r, w]) == pytest.approx(1 - tree.d[r, w], abs=TOL)  # (2.4)


@pytest.mark.parametrize("r0,w0", [(0, 0), (3, 1)])
def test_recombination_and_exchangeability(pair: tuple[Measure, Measure], r0: int, w0: int) -> None:
    tree = make_tree(pair, 15, r0, w0)
    u, d, q = tree.u, tree.d, tree.q
    for r, w in nodes(tree, extra=2):
        assert u[r, w] * d[r + 1, w] == pytest.approx(d[r, w] * u[r, w + 1], abs=TOL, rel=0)
        assert q[r, w] * (1 - q[r + 1, w]) == pytest.approx((1 - q[r, w]) * q[r, w + 1], abs=TOL, rel=0)
        a = tree.alpha
        assert a[r, w] * (1 - a[r + 1, w]) == pytest.approx((1 - a[r, w]) * a[r, w + 1], abs=TOL, rel=0)
    res = lattice_residuals(tree)
    for key in ("recombination_2_3", "exchangeability_q_2_5", "exchangeability_alpha_2_7", "risk_neutral_2_4", "martingale_one_step"):
        assert res[key] < TOL


def test_martingale_property_at_every_node(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 15, 1, 2)
    s = np.exp(tree.log_s)
    for r, w in nodes(tree):
        cond = tree.q[r, w] * s[r + 1, w] + tree.qbar[r, w] * s[r, w + 1]
        assert cond == pytest.approx(s[r, w], rel=1e-11)
    assert s[tree.r0, tree.w0] == pytest.approx(S0, rel=1e-13)


@pytest.mark.parametrize("r0,w0", [(0, 0), (2, 3)])
def test_closed_form_node_price_equals_pathwise_product(pair: tuple[Measure, Measure], r0: int, w0: int) -> None:
    tree = make_tree(pair, 10, r0, w0)
    rng = np.random.default_rng(3)
    for _ in range(30):
        eps = rng.integers(0, 2, size=tree.depth)
        r, w, price = r0, w0, S0
        for e in eps:
            price *= tree.u[r, w] if e else tree.d[r, w]
            r, w = r + e, w + (1 - e)
        assert price == pytest.approx(np.exp(tree.log_s[r, w]), rel=1e-11)
    res = path_independence_residuals(tree)
    assert res["up_vs_down_predecessor_log"] < TOL
    assert res["closed_form_vs_pathwise_log"] < TOL


def test_path_prices_vectorised_matches_closed_form(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 8)
    eps = enumerate_paths(8)
    k, r, w = terminal_nodes(tree)
    assert np.allclose(path_prices(tree, eps), terminal_prices(tree)[eps.sum(axis=1)], rtol=1e-11)
    assert np.array_equal(r + w, np.full(9, 8))


# ----- enumeration and path probabilities -----


def test_enumerate_paths_shape_and_uniqueness() -> None:
    eps = enumerate_paths(5)
    assert eps.shape == (32, 5)
    assert len({tuple(row) for row in eps}) == 32
    assert np.array_equal(np.bincount(eps.sum(axis=1)), comb(5, np.arange(6)).astype(int))


def test_path_probabilities_sum_to_one_no_truncation(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 10, 1, 1)
    eps = enumerate_paths(10)
    assert path_probabilities(tree, eps).sum() == pytest.approx(1.0, abs=TOL)
    assert path_probabilities(tree, eps, under_alpha=True).sum() == pytest.approx(1.0, abs=TOL)
    assert np.all(tree.q[:-1, :-1] > 0) and np.all(tree.q[:-1, :-1] < 1)


def test_likelihood_ratio_check_identities(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 10, 2, 1)
    lr = likelihood_ratio_check(tree)
    assert lr["path_prob_vs_moment_max_abs"] < TOL
    assert lr["path_prob_alpha_vs_moment_max_abs"] < TOL
    assert lr["likelihood_ratio_vs_price_max_rel"] < TOL
    assert lr["likelihood_ratio_vs_mixture_ratio_max_rel"] < TOL
    assert lr["total_prob_q"] == pytest.approx(1.0, abs=TOL)
    assert lr["total_prob_alpha"] == pytest.approx(1.0, abs=TOL)
    assert abs(lr["martingale_E_ST_minus_S0"]) < 1e-8


# ----- pricing -----


def brute_force_call(tree: Tree, strike: float) -> float:
    total = 0.0
    for eps in itertools.product((0, 1), repeat=tree.depth):
        r, w, prob, price = tree.r0, tree.w0, 1.0, tree.s0
        for e in eps:
            if e:
                prob *= tree.q[r, w]
                price *= tree.u[r, w]
                r += 1
            else:
                prob *= tree.qbar[r, w]
                price *= tree.d[r, w]
                w += 1
        total += prob * max(price - strike, 0.0)
    return total


@pytest.mark.parametrize("r0,w0", [(0, 0), (3, 1)])
@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_call_price_thm29_equals_backward_induction_and_bruteforce(pair: tuple[Measure, Measure], r0: int, w0: int, strike: float) -> None:
    tree = make_tree(pair, 8, r0, w0)
    st = terminal_prices(tree)
    cf = call_price_closed_form(tree, strike)
    bi = backward_induction(tree, np.maximum(st - strike, 0.0))
    assert cf["price"] == pytest.approx(bi, abs=TOL)
    assert call_price_direct(tree, strike) == pytest.approx(bi, abs=TOL)
    assert brute_force_call(tree, strike) == pytest.approx(bi, abs=TOL)
    assert cf["n_itm"] == int((st > strike).sum())
    assert 0 <= cf["Q"] <= cf["Q_alpha"] <= 1


def test_terminal_law_is_probability_and_martingale(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 25, 2, 2)
    law = terminal_law(tree)
    assert law.min() > 0
    assert law.sum() == pytest.approx(1.0, abs=TOL)
    assert terminal_law(tree, under_alpha=True).sum() == pytest.approx(1.0, abs=TOL)
    assert np.dot(law, terminal_prices(tree)) == pytest.approx(S0, rel=1e-11)


def test_general_price_equals_backward_induction(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 12, 1, 0)
    k = np.arange(13)
    payoff = np.sqrt(k + 1.0) * np.cos(k / 3.0) ** 2
    assert general_price(tree, payoff) == pytest.approx(backward_induction(tree, payoff), abs=TOL)
    # a payoff equal to 1 prices at 1, the payoff S_T prices at S_0
    assert backward_induction(tree, np.ones(13)) == pytest.approx(1.0, abs=TOL)
    assert backward_induction(tree, terminal_prices(tree)) == pytest.approx(S0, rel=1e-11)


def test_call_price_monotone_and_bounded(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 10)
    strikes = np.array([60.0, 80.0, 100.0, 120.0, 140.0])
    prices = np.array([call_price_closed_form(tree, k)["price"] for k in strikes])
    assert np.all(np.diff(prices) < 0)
    assert np.all(prices >= np.maximum(S0 - strikes, 0.0) - TOL)  # Jensen lower bound for a martingale
    assert np.all(prices <= S0 + TOL)


# ----- path-dependent claims -----


@pytest.mark.parametrize("depth", [3, 6, 10])
def test_separation_formula_matches_path_enumeration(pair: tuple[Measure, Measure], depth: int) -> None:
    tree = make_tree(pair, depth)
    eps = enumerate_paths(depth)
    pq, st = path_probabilities(tree, eps), path_prices(tree, eps)
    claims = {
        "knockout3": knockout_phi(3),
        "knockout_call": lambda e: knockout_phi(2)(e) * np.maximum(e.sum(axis=1) - depth / 2.0, 0.0),
        "first_vs_second_half": lambda e: (e[:, : depth // 2].sum(axis=1) > e[:, depth // 2 :].sum(axis=1)).astype(float),
    }
    for phi in claims.values():
        vals = np.asarray(phi(eps), dtype=float)
        eq_sep, eqs_sep = separation_prices(path_count(phi, depth), tree)
        assert eq_sep == pytest.approx(float(np.dot(pq, vals)), abs=TOL)
        assert eqs_sep == pytest.approx(float(np.dot(pq, st * vals)), abs=TOL)


@pytest.mark.parametrize("depth", [1, 2, 5, 8, 12])
@pytest.mark.parametrize("barrier", [1, 2, 5, 10])
def test_reflection_count_equals_bruteforce_barrier_count(depth: int, barrier: int) -> None:
    brute = np.zeros(depth + 1)
    for eps in itertools.product((0, 1), repeat=depth):
        walk = np.cumsum([2 * e - 1 for e in eps])
        if walk.max() < barrier:
            brute[sum(eps)] += 1
    assert np.array_equal(reflection_count(depth, barrier), brute)
    assert np.array_equal(path_count(knockout_phi(barrier), depth), brute)


# ----- edge cases -----


def test_depth_one_tree(pair: tuple[Measure, Measure]) -> None:
    tree = make_tree(pair, 1)
    assert tree.depth == 1 and tree.n_max == 1
    st = terminal_prices(tree)
    assert st.shape == (2,)
    assert st[1] == pytest.approx(S0 * tree.u[0, 0], rel=1e-12)
    assert st[0] == pytest.approx(S0 * tree.d[0, 0], rel=1e-12)
    law = terminal_law(tree)
    assert np.allclose(law, [tree.qbar[0, 0], tree.q[0, 0]], atol=TOL)
    assert law @ st == pytest.approx(S0, rel=1e-12)
    k = 0.5 * (st[0] + st[1])
    assert call_price_closed_form(tree, k)["price"] == pytest.approx(backward_induction(tree, np.maximum(st - k, 0.0)), abs=TOL)
    assert path_count(knockout_phi(1), 1).tolist() == [1.0, 0.0]
    assert reflection_count(1, 1).tolist() == [1.0, 0.0]


def test_deep_tree_has_no_underflow_or_truncation() -> None:
    tree = build_tree(BetaMeasure(2.0, 2.0), BetaMeasure(4.0, 2.0), 400, S0)
    assert np.all(np.isfinite(tree.log_s))
    law = terminal_law(tree)
    assert law.sum() == pytest.approx(1.0, abs=TOL)
    assert np.all(tree.q[:400, :400][np.tril(np.ones((400, 400)))[::-1].astype(bool)] > 0)


@pytest.mark.parametrize(
    "kwargs",
    [dict(depth=0), dict(depth=-3), dict(depth=5, s0=0.0), dict(depth=5, s0=-1.0), dict(depth=5, r0=-1), dict(depth=5, w0=-2)],
)
def test_build_tree_invalid_inputs(kwargs: dict) -> None:
    mu_q, mu_a = beta_pair()
    with pytest.raises(ValueError):
        build_tree(mu_q, mu_a, **kwargs)


def test_shape_and_range_errors() -> None:
    tree = make_tree(beta_pair(), 5)
    with pytest.raises(ValueError):
        backward_induction(tree, np.ones(5))
    with pytest.raises(ValueError):
        general_price(tree, np.ones(7))
    with pytest.raises(ValueError):
        enumerate_paths(0)
    with pytest.raises(ValueError):
        enumerate_paths(25)
