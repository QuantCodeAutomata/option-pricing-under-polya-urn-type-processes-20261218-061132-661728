"""Discrete Polya-urn binomial tree: moment-ratio construction and verification of recombination, exchangeability and
martingale properties (paper Section 2.1-2.3; Theorems 2.3, 2.7, eqs. (2.3)-(2.10), (2.26)).

Run: python -m exp.exp1
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta as beta_dist

from data.generate_synthetic import likelihood_ratio_ordered_pairs, three_point_pair
from src import config
from src.measures import BetaMeasure, DensityMeasure, DiscreteMeasure, Measure
from src.pricing import likelihood_ratio_check
from src.reporting import write_json, write_table
from src.tree import build_tree, lattice_residuals, path_independence_residuals


def analyse_pair(name: str, mu_q: Measure, mu_alpha: Measure, depth: int, s0: float) -> dict:
    """All checks of Section 2 for one pair of mixing measures; returns one summary row."""
    tree = build_tree(mu_q, mu_alpha, depth, s0, *config.EXP1_R0_W0)
    res = lattice_residuals(tree)
    path = path_independence_residuals(tree)
    lr = likelihood_ratio_check(build_tree(mu_q, mu_alpha, config.EXP1_PATH_DEPTH, s0, *config.EXP1_R0_W0))
    row = {"pair": name, "depth": depth}
    row.update({f"res_{k}": v for k, v in res.items()})
    row.update({f"path_{k}": v for k, v in path.items()})
    row.update({f"enum_{k}": v for k, v in lr.items()})
    row["admissible"] = bool(res["min_alpha_minus_q"] > 0 and res["max_u_minus_1_min"] > -0.0 and res["max_d"] < 1)
    row["max_identity_residual"] = max(
        res[k] for k in ("recombination_2_3", "exchangeability_q_2_5", "exchangeability_alpha_2_7", "risk_neutral_2_4", "martingale_one_step")
    )
    return row


def classical_urn_check(depth: int) -> list[dict]:
    """mu_q = Beta(a, b): q_{r,w} = (r+a)/(r+w+a+b) (classical Polya urn, Section 2.1)."""
    rows = []
    r, w = np.meshgrid(np.arange(depth), np.arange(depth), indexing="ij")
    mask = r + w <= depth - 1
    for a, b in config.EXP1_BETA_CASES:
        tree = build_tree(BetaMeasure(a, b), BetaMeasure(a + 2.0, b), depth, config.S0)
        pred = (r + a) / (r + w + a + b)
        err = np.abs(tree.q[:depth, :depth] - pred)[mask].max()
        rows.append({"mu_q": f"Beta({a:g},{b:g})", "max_abs_error_vs_polya_urn": float(err)})
    return rows


def quadrature_check(depth: int = 20) -> dict:
    """Moment ratios from adaptive quadrature (scipy.integrate.quad) vs the closed Beta-function form."""
    a, b = config.EXP1_BETA_Q
    closed = build_tree(BetaMeasure(a, b), BetaMeasure(*config.EXP1_BETA_ALPHA), depth, config.S0)
    quad = build_tree(
        DensityMeasure(lambda x: beta_dist.pdf(x, a, b)),
        DensityMeasure(lambda x: beta_dist.pdf(x, *config.EXP1_BETA_ALPHA)),
        depth,
        config.S0,
    )
    return {
        "depth": depth,
        "max_abs_q_diff": float(np.abs(closed.q - quad.q).max()),
        "max_abs_alpha_diff": float(np.abs(closed.alpha - quad.alpha).max()),
    }


def main() -> dict:
    depth, s0 = config.EXP1_DEPTH, config.S0
    pairs = dict(likelihood_ratio_ordered_pairs())
    pairs["ThreePoint(0.3,0.5,0.7)"] = three_point_pair()
    rows = [analyse_pair(name, mq, ma, depth, s0) for name, (mq, ma) in pairs.items()]
    write_table("exp1_identities.csv", rows)
    urn = classical_urn_check(depth)
    write_table("exp1_classical_urn.csv", urn)
    quad = quadrature_check()
    summary = {
        "max_identity_residual_all_pairs": max(r["max_identity_residual"] for r in rows),
        "all_pairs_admissible": all(r["admissible"] for r in rows),
        "max_classical_urn_error": max(r["max_abs_error_vs_polya_urn"] for r in urn),
        "quadrature_vs_closed_form": quad,
        "tolerance": config.TOL_IDENTITY,
    }
    write_json("exp1_summary.json", summary)
    for r in rows:
        print(f"{r['pair']:<26} max identity residual {r['max_identity_residual']:.2e}  min(alpha-q) {r['res_min_alpha_minus_q']:.3f}")
    print(summary)
    return summary


if __name__ == "__main__":
    main()
