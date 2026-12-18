"""Path-dependent claims: combinatorial separation (Proposition 2.12), reflection-principle barrier pricing
(Example 2.13) and maturity-consistent implied binomial trees (Proposition 2.14, Remark 2.15).

Run: python -m exp.exp3
"""

from __future__ import annotations

import time

import numpy as np

from data.generate_synthetic import (
    de_finetti_terminal_law,
    hypergeometric_exchangeable_law,
    likelihood_ratio_ordered_pairs,
    non_extendable_exchangeable_law,
    random_beta_pairs,
    three_point_pair,
)
from src import config
from src.implied import fit_mixing_measure, recovered_measure
from src.pricing import knockout_phi, path_count, reflection_count, separation_prices
from src.reporting import write_json, write_table
from src.tree import build_tree, enumerate_paths, path_prices, path_probabilities, terminal_prices


def _claims(depth: int) -> dict:
    """Path functionals Phi(eps): knockouts F(|eps|) 1{max(R_t - W_t) < b} and a non-lattice-barrier functional."""
    out = {}
    for b in config.EXP3_BARRIERS:
        ko = knockout_phi(b)
        out[f"knockout_b{b}_call_on_k"] = lambda e, ko=ko: ko(e) * np.maximum(e.sum(axis=1) - depth / 2.0, 0.0)
        out[f"knockout_b{b}_indicator"] = ko
    # number of down-moves in the first half exceeds the number in the second half (neither count-only nor barrier)
    out["first_half_vs_second_half"] = lambda e: (e[:, : depth // 2].sum(axis=1) > e[:, depth // 2 :].sum(axis=1)).astype(float)
    return out


def separation_vs_enumeration() -> list[dict]:
    """Proposition 2.12 against brute-force enumeration of all 2^T paths (path probabilities are products of q or alpha)."""
    pairs = dict(likelihood_ratio_ordered_pairs())
    pairs["ThreePoint(0.3,0.5,0.7)"] = three_point_pair()
    rows = []
    for T in config.EXP3_ENUM_DEPTHS:
        eps = enumerate_paths(T)
        for name, (mu_q, mu_a) in pairs.items():
            tree = build_tree(mu_q, mu_a, T, config.S0)
            pq = path_probabilities(tree, eps)
            st = path_prices(tree, eps)
            for cname, phi in _claims(T).items():
                vals = np.asarray(phi(eps), dtype=float)
                eq_brute = float(np.dot(pq, vals))
                eqs_brute = float(np.dot(pq, st * vals))
                eq_sep, eqs_sep = separation_prices(path_count(phi, T), tree)
                rows.append(
                    {
                        "T": T, "pair": name, "claim": cname,
                        "EQ_brute": eq_brute, "EQ_separation": eq_sep,
                        "EQ_ST_Phi_brute": eqs_brute, "EQ_ST_Phi_separation": eqs_sep,
                        "abs_err_EQ": abs(eq_brute - eq_sep), "abs_err_EQ_ST_Phi": abs(eqs_brute - eqs_sep),
                    }
                )
    return rows


def reflection_vs_bruteforce() -> list[dict]:
    """Example 2.13: N(k) = C(T,k) - C(T,k-b) for 2k - T < b against explicit counting of surviving lattice paths."""
    rows = []
    for T in (6, 10, 15, 20):
        for b in config.EXP3_BARRIERS:
            brute = path_count(knockout_phi(b), T)
            refl = reflection_count(T, b)
            rows.append(
                {"T": T, "b": b, "max_abs_count_diff": float(np.abs(brute - refl).max()), "total_surviving_paths": float(brute.sum())}
            )
    return rows


def calibration_speed() -> dict:
    """Reprice one knockout claim for many (mu_q, mu_alpha) pairs: separation with a fixed N_Phi vs rebuilding the tree
    and summing over all 2^T paths for every pair."""
    T, b = config.EXP3_REPRICE_DEPTH, config.EXP3_BARRIERS[1]
    rng = np.random.default_rng(config.SEED)
    pairs = random_beta_pairs(config.EXP3_REPRICE_PAIRS, rng)
    phi = knockout_phi(b)
    t0 = time.perf_counter()
    counts = path_count(phi, T)
    t_count = time.perf_counter() - t0
    t0 = time.perf_counter()
    sep = [separation_prices(counts, build_tree(mq, ma, T, config.S0)) for mq, ma in pairs]
    t_sep = time.perf_counter() - t0
    n_brute = config.EXP3_REPRICE_BRUTE_PAIRS
    eps = enumerate_paths(T)
    t0 = time.perf_counter()
    brute = []
    for mq, ma in pairs[:n_brute]:
        tree = build_tree(mq, ma, T, config.S0)
        vals = phi(eps)
        pq = path_probabilities(tree, eps)
        brute.append((float(np.dot(pq, vals)), float(np.dot(pq, path_prices(tree, eps) * vals))))
    t_brute = (time.perf_counter() - t0) / n_brute
    err = max(max(abs(sep[i][0] - brute[i][0]), abs(sep[i][1] - brute[i][1])) for i in range(n_brute))
    return {
        "T": T, "b": b, "n_pairs_separation": len(pairs), "n_pairs_bruteforce": n_brute,
        "seconds_N_Phi_once": t_count,
        "seconds_per_pair_separation": t_sep / len(pairs),
        "seconds_per_pair_bruteforce": t_brute,
        "speedup_per_pair": t_brute / (t_sep / len(pairs)),
        "max_abs_diff_vs_bruteforce": err,
    }


def _grid() -> np.ndarray:
    return np.linspace(0.0, 1.0, config.EXP3_GRID_CELLS + 1)  # contains the atoms 0.4, 0.6 and the endpoints


def implied_tree_recovery(name: str, mu_q, mu_a, N: int) -> dict:
    """Recover (mu_q, mu_alpha) from the terminal law p_k and terminal prices s_k (Proposition 2.14) and compare the
    one-step probabilities q_{r,w}, alpha_{r,w} (r + w <= N - 1) of the recovered tree with the original."""
    tree = build_tree(mu_q, mu_a, N, config.S0)
    p = de_finetti_terminal_law(mu_q, N)
    s = terminal_prices(tree)
    x = _grid()
    fit_q = fit_mixing_measure(p, x, config.EXP3_FEASIBILITY_TOL)
    fit_a = fit_mixing_measure(s * p / config.S0, x, config.EXP3_FEASIBILITY_TOL)
    rec = build_tree(recovered_measure(fit_q, x), recovered_measure(fit_a, x), N, config.S0)
    r, w = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    mask = r + w <= N - 1
    return {
        "case": name, "N": N, "grid_points": len(x),
        "residual_max_mu_q": fit_q.residual_max, "residual_max_mu_alpha": fit_a.residual_max,
        "feasible_mu_q": fit_q.feasible, "feasible_mu_alpha": fit_a.feasible,
        "max_abs_q_diff": float(np.abs(rec.q[:N, :N] - tree.q[:N, :N])[mask].max()),
        "max_abs_alpha_diff": float(np.abs(rec.alpha[:N, :N] - tree.alpha[:N, :N])[mask].max()),
        "max_rel_terminal_price_diff": float(np.max(np.abs(terminal_prices(rec) / s - 1.0))),
    }


def negative_control(name: str, p: np.ndarray) -> dict:
    """Moment-feasibility test for a terminal law that is not a de Finetti mixture."""
    N = len(p) - 1
    fit = fit_mixing_measure(p, _grid(), config.EXP3_FEASIBILITY_TOL)
    return {"case": name, "N": N, "residual_max_mu_q": fit.residual_max, "residual_l1_mu_q": fit.residual_l1, "feasible_mu_q": fit.feasible}


def main() -> dict:
    sep = separation_vs_enumeration()
    write_table("exp3_separation.csv", sep)
    refl = reflection_vs_bruteforce()
    write_table("exp3_reflection.csv", refl)
    speed = calibration_speed()
    N = config.EXP3_IMPLIED_N
    pos = [
        implied_tree_recovery("TwoPoint(0.4,0.6)", *likelihood_ratio_ordered_pairs()["TwoPoint(0.4,0.6)"], N),
        implied_tree_recovery("Beta(2,2)/Beta(4,2)", *likelihood_ratio_ordered_pairs()["Beta(2,2)/Beta(4,2)"], N),
    ]
    neg = [
        negative_control(f"hypergeometric (N draws of {2 * N} balls, {N} red)", hypergeometric_exchangeable_law(N, N, 2 * N)),
        negative_control("exactly N/2 ones", non_extendable_exchangeable_law(N)),
    ]
    write_table("exp3_implied_positive.csv", pos)
    write_table("exp3_implied_negative.csv", neg)
    summary = {
        "max_abs_err_EQ": max(r["abs_err_EQ"] for r in sep),
        "max_abs_err_EQ_ST_Phi": max(r["abs_err_EQ_ST_Phi"] for r in sep),
        "n_separation_cases": len(sep),
        "max_reflection_count_diff": max(r["max_abs_count_diff"] for r in refl),
        "calibration_speed": speed,
        "implied_positive": pos, "implied_negative": neg,
    }
    write_json("exp3_summary.json", summary)
    print(summary)
    return summary


if __name__ == "__main__":
    main()
