"""Scaling limit I: convergence of n-step Polya-urn tree call prices to the generalised Black-Scholes formula
(paper Sections 3.1-3.4; Corollary 3.6, Propositions 3.3 and 3.13, Sections 3.4.2 and 3.4.3).

Run: python -m exp.exp4
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from src import config
from src.limit_model import (
    Lambda,
    Prior,
    atoms,
    beta_family_limits,
    beta_family_priors,
    bs_call,
    limit_call_price,
    solve_a_K,
)
from src.measures import BetaMeasure, DiscreteMeasure, Measure
from src.pricing import call_price_closed_form
from src.reporting import write_json, write_table
from src.tree import Tree, backward_induction, build_tree, terminal_prices

T = config.T_MATURITY


def h_n(n: int) -> float:
    """Scaling step h_n = sqrt(Delta_n) with Delta_n = T/n (Section 3.1)."""
    return float(np.sqrt(T / n))


def xi_n(theta: np.ndarray, n: int) -> np.ndarray:
    """Atoms xi_{n,i} = (1 + theta_i h_n) / 2 of the n-step finite mixtures (Section 3.4.2)."""
    xi = (1.0 + np.asarray(theta, dtype=float) * h_n(n)) / 2.0
    if np.any(xi <= 0) or np.any(xi >= 1):
        raise ValueError("need |theta_i| h_n < 1")
    return xi


def normalised_alpha_weights(w_q: tuple, ratio: tuple) -> np.ndarray:
    """w'_i proportional to ratio_i * w_i, normalised to sum one; w'_i / w_i is non-decreasing for non-decreasing ratio."""
    w_a = np.asarray(ratio, dtype=float) * np.asarray(w_q, dtype=float)
    return w_a / w_a.sum()


def families() -> list[dict]:
    """All (family, parameters) cases: measure builder for n-step tree and the limiting priors (nu_q, nu_alpha)."""
    cases: list[dict] = []
    for kappa in config.EXP4_KAPPAS:
        for delta in config.EXP4_DELTAS:
            def build(n: int, kappa=kappa, delta=delta) -> tuple[Measure, Measure]:
                if n <= delta**2 / kappa**2:
                    raise ValueError("need n > delta^2 / kappa^2")
                s = delta * np.sqrt(n)
                return BetaMeasure(n * kappa, n * kappa), BetaMeasure(n * kappa + s, n * kappa - s)

            q, a = beta_family_priors(kappa, delta, T)
            cases.append({"family": "beta", "name": f"Beta(kappa={kappa},delta={delta})", "build": build, "q": q, "a": a,
                          "n_min": int(np.floor(delta**2 / kappa**2)) + 1,
                          "bs_total_vol": float(np.sqrt(beta_family_limits(kappa, delta, T)["Sigma2"]))})
    w_q = np.asarray(config.EXP4_MIX_W_Q)
    w_a = normalised_alpha_weights(config.EXP4_MIX_W_Q, config.EXP4_MIX_RATIO)
    theta = np.asarray(config.EXP4_MIX_THETA)
    cases.append({
        "family": "finite_mixture", "name": "FiniteMixture(m=3)",
        "build": lambda n: (DiscreteMeasure(xi_n(theta, n), w_q), DiscreteMeasure(xi_n(theta, n), w_a)),
        "q": atoms(w_q, theta), "a": atoms(w_a, theta), "n_min": 1, "bs_total_vol": None,
    })
    tk_theta = np.asarray(config.EXP4_TAK_THETA)
    tk_w = np.asarray(config.EXP4_TAK_W)
    cases.append({
        "family": "takaoka", "name": "Takaoka(mu_q=delta_1/2)",
        "build": lambda n: (DiscreteMeasure(np.array([0.5]), np.array([1.0])), DiscreteMeasure(xi_n(tk_theta, n), tk_w)),
        "q": atoms([1.0], [0.0]), "a": atoms(tk_w, tk_theta), "n_min": 1, "bs_total_vol": None,
    })
    th0, sg = config.EXP4_BS_THETA0, config.EXP4_BS_SIGMA
    cases.append({
        "family": "black_scholes", "name": f"BS(theta0={th0},sigma={sg})",
        "build": lambda n: (DiscreteMeasure(xi_n([th0], n), np.array([1.0])), DiscreteMeasure(xi_n([th0 + sg], n), np.array([1.0]))),
        "q": atoms([1.0], [th0]), "a": atoms([1.0], [th0 + sg]), "n_min": 1, "bs_total_vol": float(sg * np.sqrt(T)),
    })
    return cases


def quadrature_call(q: Prior, a: Prior, K: float) -> float:
    """Independent evaluation of E^Q[(S_0 Lambda(T, X_T) - K)_+] with X_T ~ sum_i w_i N(a_i T, T + v_i T^2) (Corollary 3.6)."""
    sd = np.sqrt(T + q.v * T**2)
    a_K = solve_a_K(q, a, T, K / config.S0)
    total = 0.0
    for wi, mi, si in zip(q.w, q.a * T, sd):
        f = lambda x: max(config.S0 * float(Lambda(q, a, T, np.array(x))) - K, 0.0) * norm.pdf(x, mi, si)
        pts = None if a_K is None else [a_K]
        lo, hi = mi - 12 * si, mi + 12 * si
        if a_K is not None:
            lo, hi = min(lo, a_K - 1.0), max(hi, a_K + 1.0)
        total += wi * quad(f, lo, hi, points=pts, epsabs=1e-12, epsrel=1e-12, limit=400)[0]
    return total


def tree_prices(tree: Tree, strikes: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Call prices on the tree by Theorem 2.9 and by backward induction."""
    st = terminal_prices(tree)
    cf = np.array([call_price_closed_form(tree, K)["price"] for K in strikes])
    bi = np.array([backward_induction(tree, np.maximum(st - K, 0.0)) for K in strikes])
    return cf, bi


def prop33_error(tree: Tree, q: Prior, a: Prior, n: int) -> dict[str, float]:
    """sup over (j, k) in K_n(t0, M) of |s^(n)(k, j-k) / (S_0 Lambda(t_j, x_jk)) - 1| (Proposition 3.3), x_jk = (2k-j) h_n."""
    t0, M = config.EXP4_PROP33_T0, config.EXP4_PROP33_M
    h = h_n(n)
    sup_rel, sup_abs, count = 0.0, 0.0, 0
    for j in range(int(np.ceil(t0 * n / T)), n + 1):
        k = np.arange(j + 1)
        x = (2 * k - j) * h
        keep = np.abs(x) <= M
        if not keep.any():
            continue
        s_tree = np.exp(tree.log_s[k[keep], j - k[keep]])
        s_lim = config.S0 * Lambda(q, a, j * T / n, x[keep])
        sup_rel = max(sup_rel, float(np.max(np.abs(s_tree / s_lim - 1.0))))
        sup_abs = max(sup_abs, float(np.max(np.abs(s_tree - s_lim))))
        count += int(keep.sum())
    return {"prop33_sup_rel_err": sup_rel, "prop33_sup_abs_err": sup_abs, "prop33_nodes": count}


def run() -> tuple[list[dict], list[dict], dict]:
    conv_rows: list[dict] = []
    limit_rows: list[dict] = []
    strikes = config.EXP4_STRIKES
    for case in families():
        q, a = case["q"], case["a"]
        lim = np.array([limit_call_price(q, a, T, K, config.S0) for K in strikes])
        quad_ref = np.array([quadrature_call(q, a, K) for K in strikes])
        row = {"case": case["name"], "family": case["family"], "max_abs_limit_vs_quadrature": float(np.abs(lim - quad_ref).max())}
        if case["bs_total_vol"] is not None:
            bs = np.array([bs_call(config.S0, K, case["bs_total_vol"]) for K in strikes])
            row["bs_total_vol"] = case["bs_total_vol"]
            row["max_abs_limit_vs_black_scholes"] = float(np.abs(lim - bs).max())
        limit_rows.append(row)
        for n in config.EXP4_N_VALUES:
            if n < case["n_min"]:
                continue
            mu_q, mu_a = case["build"](n)
            tree = build_tree(mu_q, mu_a, n, config.S0)
            cf, bi = tree_prices(tree, strikes)
            err = np.abs(cf - lim)
            conv_rows.append({
                "case": case["name"], "family": case["family"], "n": n,
                "max_abs_err_vs_limit": float(err.max()), "argmax_K": strikes[int(err.argmax())],
                "max_abs_err_thm29_vs_backward": float(np.abs(cf - bi).max()),
                **prop33_error(tree, q, a, n),
            })
    rates = {}
    for name in dict.fromkeys(r["case"] for r in conv_rows):
        sel = [r for r in conv_rows if r["case"] == name]
        ns = np.log([r["n"] for r in sel])
        es = np.log([max(r["max_abs_err_vs_limit"], 1e-300) for r in sel])
        rates[name] = float(-np.polyfit(ns, es, 1)[0])
    return conv_rows, limit_rows, rates


def main() -> dict:
    conv, lim, rates = run()
    write_table("exp4_convergence.csv", conv)
    write_table("exp4_limit_checks.csv", lim)
    summary = {
        "empirical_error_decay_exponent": rates,
        "max_abs_limit_vs_quadrature": max(r["max_abs_limit_vs_quadrature"] for r in lim),
        "max_abs_limit_vs_black_scholes": max(r["max_abs_limit_vs_black_scholes"] for r in lim if "max_abs_limit_vs_black_scholes" in r),
        "max_abs_thm29_vs_backward": max(r["max_abs_err_thm29_vs_backward"] for r in conv),
        "error_at_largest_n": {r["case"]: r["max_abs_err_vs_limit"] for r in conv if r["n"] == max(config.EXP4_N_VALUES)},
        "error_at_smallest_n": {r["case"]: r["max_abs_err_vs_limit"] for r in conv if r["n"] == min(x["n"] for x in conv if x["case"] == r["case"])},
        "all_errors_decrease_from_smallest_to_largest_n": all(
            [x for x in conv if x["case"] == c and x["n"] == max(config.EXP4_N_VALUES)][0]["max_abs_err_vs_limit"]
            < [x for x in conv if x["case"] == c][0]["max_abs_err_vs_limit"]
            for c in rates
        ),
    }
    write_json("exp4_summary.json", summary)
    print(summary)
    return summary


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
