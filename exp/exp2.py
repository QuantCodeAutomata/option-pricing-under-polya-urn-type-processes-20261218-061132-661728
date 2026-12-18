"""Closed-form European option pricing on Polya-urn trees: moment-integral formulas vs backward induction and Monte
Carlo (paper Section 2.3; Theorems 2.6 and 2.9, Remark 2.10, eqs. (2.34)-(2.35)).

Run: python -m exp.exp2 [--full]
"""

from __future__ import annotations

import argparse

import numpy as np

from data.generate_synthetic import likelihood_ratio_ordered_pairs
from src import config
from src.measures import BetaMeasure, DiscreteMeasure, Measure
from src.pricing import (
    call_price_closed_form,
    call_price_direct,
    general_price,
    likelihood_ratio_check,
    mc_price,
    mc_prob_alpha,
    terminal_law,
    terminal_law_quadrature,
)
from src.reporting import write_json, write_table
from src.tree import backward_induction, build_tree, terminal_prices


def pair_library() -> dict[str, tuple[Measure, Measure]]:
    """Beta pairs and two-point mixtures with mu_alpha dominating mu_q in likelihood-ratio order."""
    base = likelihood_ratio_ordered_pairs()
    atoms, w_q = config.EXP2_DISCRETE_Q
    return {
        "Beta(2,2)/Beta(4,2)": base["Beta(2,2)/Beta(4,2)"],
        "Beta(1,1)/Beta(3,1)": base["Beta(1,1)/Beta(3,1)"],
        "TwoPoint(0.4,0.6)": (
            DiscreteMeasure(np.array(atoms), np.array(w_q)),
            DiscreteMeasure(np.array(atoms), np.array(config.EXP2_DISCRETE_ALPHA_WEIGHTS)),
        ),
    }


def run(n_paths: int) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(config.SEED)
    rows: list[dict] = []
    for name, (mu_q, mu_a) in pair_library().items():
        for r0, w0 in config.EXP2_INITIAL_STATES:
            for T in config.EXP2_MATURITIES:
                tree = build_tree(mu_q, mu_a, T, config.S0, r0, w0)
                st = terminal_prices(tree)
                law_q = terminal_law(tree)
                law_quad = terminal_law_quadrature(mu_q, T, r0, w0)
                law_diff = float(np.abs(law_q - law_quad).max())
                k_idx = np.arange(T + 1)
                # digital payoff F(k) = 1_{k >= m} with m = T/2 and a general payoff F on Z_+
                m = T // 2
                digital = (k_idx >= m).astype(float)
                general = np.sqrt(k_idx + 1.0) * np.cos(k_idx / 3.0) ** 2
                dig_cf = general_price(tree, digital)
                dig_bi = backward_induction(tree, digital)
                gen_cf = general_price(tree, general)
                gen_bi = backward_induction(tree, general)
                dig_mc, dig_se = mc_price(tree, digital, n_paths, rng)
                gen_mc, gen_se = mc_price(tree, general, n_paths, rng)
                for K in config.EXP2_STRIKES:
                    cf = call_price_closed_form(tree, K)
                    direct = call_price_direct(tree, K)
                    bi = backward_induction(tree, np.maximum(st - K, 0.0))
                    itm = st > K
                    qa_mc, qa_se = mc_prob_alpha(tree, itm, n_paths, rng)
                    q_mc, q_se = mc_price(tree, itm.astype(float), n_paths, rng)
                    call_mc = tree.s0 * qa_mc - K * q_mc
                    call_se = float(np.hypot(tree.s0 * qa_se, K * q_se))
                    pay = np.maximum(st - K, 0.0)
                    mc_dir, mc_dir_se = mc_price(tree, pay, n_paths, rng)
                    rows.append(
                        {
                            "pair": name, "R0": r0, "W0": w0, "T": T, "K": K, "S0": tree.s0,
                            "call_thm29": cf["price"], "call_thm26": direct, "call_backward": bi,
                            "call_mc_thm29": call_mc, "call_mc_se": call_se,
                            "call_mc_direct": mc_dir, "call_mc_direct_se": mc_dir_se,
                            "Q_alpha_ST_gt_K": cf["Q_alpha"], "Q_ST_gt_K": cf["Q"], "n_itm": cf["n_itm"],
                            "itm_is_upper_interval": bool(np.all(np.diff(itm.astype(int)) >= 0)),
                            "abs_err_thm29_vs_backward": abs(cf["price"] - bi),
                            "abs_err_thm26_vs_backward": abs(direct - bi),
                            "mc_z_thm29": (call_mc - cf["price"]) / call_se,
                            "mc_z_direct": (mc_dir - bi) / mc_dir_se,
                            "digital_cf": dig_cf, "digital_backward": dig_bi, "digital_mc": dig_mc, "digital_mc_se": dig_se,
                            "general_cf": gen_cf, "general_backward": gen_bi, "general_mc": gen_mc, "general_mc_se": gen_se,
                            "law_closed_vs_quadrature": law_diff,
                            "martingale_E_ST_minus_S0": float(np.dot(law_q, st) - tree.s0),
                        }
                    )
    path_rows = []
    for name, (mu_q, mu_a) in pair_library().items():
        for r0, w0 in config.EXP2_INITIAL_STATES:
            lr = likelihood_ratio_check(build_tree(mu_q, mu_a, config.EXP2_PATH_CHECK_DEPTH, config.S0, r0, w0))
            path_rows.append({"pair": name, "R0": r0, "W0": w0, **lr})
    return rows, {"path_rows": path_rows}


def main(full: bool = False) -> dict:
    n_paths = config.EXP2_MC_PATHS_PAPER if full else config.EXP2_MC_PATHS_RUN
    rows, extra = run(n_paths)
    write_table("exp2_call_prices.csv", rows)
    write_table("exp2_path_identities.csv", extra["path_rows"])
    summary = {
        "mc_paths": n_paths,
        "n_cases": len(rows),
        "max_abs_err_thm29_vs_backward": max(r["abs_err_thm29_vs_backward"] for r in rows),
        "max_abs_err_thm26_vs_backward": max(r["abs_err_thm26_vs_backward"] for r in rows),
        "max_abs_digital_cf_vs_backward": max(abs(r["digital_cf"] - r["digital_backward"]) for r in rows),
        "max_abs_general_cf_vs_backward": max(abs(r["general_cf"] - r["general_backward"]) for r in rows),
        "max_law_closed_vs_quadrature": max(r["law_closed_vs_quadrature"] for r in rows),
        "max_abs_z_mc_thm29": max(abs(r["mc_z_thm29"]) for r in rows),
        "max_abs_z_mc_direct": max(abs(r["mc_z_direct"]) for r in rows),
        "frac_abs_z_below_3_thm29": float(np.mean([abs(r["mc_z_thm29"]) < 3 for r in rows])),
        "frac_abs_z_below_3_direct": float(np.mean([abs(r["mc_z_direct"]) < 3 for r in rows])),
        "all_itm_sets_upper_intervals": all(r["itm_is_upper_interval"] for r in rows),
        "max_path_prob_vs_moment": max(r["path_prob_vs_moment_max_abs"] for r in extra["path_rows"]),
        "max_likelihood_ratio_vs_price_rel": max(r["likelihood_ratio_vs_price_max_rel"] for r in extra["path_rows"]),
        "max_likelihood_ratio_vs_mixture_ratio": max(r["likelihood_ratio_vs_mixture_ratio_max_rel"] for r in extra["path_rows"]),
        "max_abs_martingale_error": max(abs(r["martingale_E_ST_minus_S0"]) for r in rows),
    }
    write_json("exp2_summary.json", summary)
    print(summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper-scale configuration")
    main(ap.parse_args().full)
