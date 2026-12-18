"""Implied volatility analysis: uniform single-maturity smile approximation (Proposition 3.16) and long-maturity
ATM implied volatility (Proposition 3.17); flat vs. smiling implied volatilities of Gaussian vs. mixture priors.

Run: python -m exp.exp6
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import ndtri  # noqa: E402

from src import config  # noqa: E402
from src.limit_model import atoms, gaussian, implied_total_vol, limit_call_price  # noqa: E402
from src.reporting import results_path, write_json, write_table  # noqa: E402
from src.smile import (  # noqa: E402
    atm_total_vol, c_infinity_finite, c_infinity_gaussian, construction_priors, lognormal_mixture_quantile,
    lognormal_quantile, quantile_cell_levels, select_D, target_call_price, two_point_quantile,
)

T = config.EXP6_T_SMILE
S0 = config.EXP6_S0


def target_laws() -> dict[str, tuple]:
    """Target laws rho on (0, inf) with mean one: (quantile function, jump levels of the quantile function)."""
    vals, probs = config.EXP6_TWO_POINT_TARGET
    return {
        "lognormal": (lognormal_quantile(config.EXP6_LOGNORMAL_SIGMA), ()),
        "two_point": (two_point_quantile(vals, probs), (float(probs[0]),)),
        "left_skewed_mixture": (
            lognormal_mixture_quantile(config.EXP6_SKEW_WEIGHTS, config.EXP6_SKEW_MEANS, config.EXP6_SKEW_VOLS), ()),
    }


def smile_approximation() -> tuple[list[dict], list[dict]]:
    """Sup-norm error of the m-level construction against the target call prices, and implied-vol tables."""
    strikes = np.asarray(config.EXP6_STRIKES)
    err_rows, iv_rows = [], []
    for name, (quantile, jumps) in target_laws().items():
        target = np.array([target_call_price(quantile, K, jumps) for K in strikes])
        for m in config.EXP6_LEVELS:
            levels = quantile_cell_levels(quantile, m, jumps)
            D, gap = select_D(levels, T, m, config.EXP6_D_START, config.EXP6_D_MAX, config.EXP6_D_MC_DRAWS, config.SEED)
            q, a = construction_priors(levels, D)
            price = np.array([limit_call_price(q, a, T, K, S0) for K in strikes])
            err = np.abs(price - target)
            err_rows.append({
                "target": name, "m": m, "D_m": D, "E_abs_Lambda_minus_L_m": gap, "criterion_2_pow_minus_m": 2.0**-m,
                "sup_abs_call_error": float(err.max()), "argmax_K": float(strikes[err.argmax()]),
                "levels_nondecreasing": bool(np.all(np.diff(levels) >= -1e-12)), "mean_level": float(levels.mean()),
            })
            if m == config.EXP6_LEVELS[-1]:
                for K in config.EXP6_SMILE_STRIKE_IV:
                    p_t = target_call_price(quantile, K, jumps)
                    iv_rows.append({"source": f"construction_m{m}:{name}", "K": K,
                                    "implied_total_vol_model": implied_total_vol(limit_call_price(q, a, T, K, S0), S0, K),
                                    "implied_total_vol_target": implied_total_vol(p_t, S0, K)})
    return err_rows, iv_rows


def prior_pair_smiles() -> list[dict]:
    """Implied total volatilities across strikes for Gaussian (flat) and mixture priors at maturity T."""
    w_q = np.asarray(config.EXP6_MIXTURE_SMILE_W)
    w_a = np.asarray(config.EXP6_MIXTURE_SMILE_RATIO) * w_q
    pairs = {
        "gaussian": (gaussian(0.0, config.EXP6_GAUSS_V), gaussian(config.EXP6_GAUSS_M, config.EXP6_GAUSS_V)),
        "three_point_mixture": (atoms(w_q, config.EXP6_MIXTURE_SMILE_THETA),
                                atoms(w_a / w_a.sum(), config.EXP6_MIXTURE_SMILE_THETA)),
    }
    rows = []
    for name, (q, a) in pairs.items():
        for K in config.EXP6_SMILE_STRIKE_IV:
            rows.append({"source": name, "K": K, "implied_total_vol_target": float("nan"),
                         "implied_total_vol_model": implied_total_vol(limit_call_price(q, a, T, K, S0), S0, K)})
    return rows


def atm_decay() -> list[dict]:
    """Sigma_ATM(T) for the Gaussian pair and a finite-support pair, against its limit 2 Phi^-1((1 + c_inf)/2)."""
    v, m = config.EXP6_GAUSS_V, config.EXP6_GAUSS_M
    w = np.asarray(config.EXP6_FINITE_W)
    w_a = np.asarray(config.EXP6_FINITE_RATIO) * w
    qf, af = atoms(w, config.EXP6_FINITE_THETA), atoms(w_a / w_a.sum(), config.EXP6_FINITE_THETA)
    pairs = {
        "gaussian": (gaussian(0.0, v), gaussian(m, v), c_infinity_gaussian(v, m)),
        "finite_support": (qf, af, c_infinity_finite(qf, af)),
    }
    rows = []
    for name, (q, a, c_inf) in pairs.items():
        limit = float(2.0 * ndtri((1.0 + c_inf) / 2.0))
        for Tm in config.EXP6_ATM_MATURITIES:
            sigma_atm, price = atm_total_vol(q, a, Tm)
            rows.append({"prior_pair": name, "T": Tm, "E_Q_ST_minus_S0_plus_over_S0": price, "c_inf": c_inf,
                         "Sigma_ATM": sigma_atm, "Sigma_ATM_limit": limit, "Sigma_ATM_over_sqrtT": sigma_atm / np.sqrt(Tm)})
    return rows


def make_figure(err_rows: list[dict], smiles: list[dict], atm: list[dict]) -> None:
    """Static figure: sup-norm error vs m, implied smiles, ATM decay."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name in dict.fromkeys(r["target"] for r in err_rows):
        sel = [r for r in err_rows if r["target"] == name]
        ax[0].semilogy([r["m"] for r in sel], [r["sup_abs_call_error"] for r in sel], marker="o", label=name)
    ax[0].set_xlabel("dyadic level m")
    ax[0].set_ylabel("sup_K |C_m(K) - target(K)|")
    ax[0].set_title("Proposition 3.16: uniform smile approximation")
    ax[0].legend()
    for name in dict.fromkeys(r["source"] for r in smiles):
        sel = [r for r in smiles if r["source"] == name]
        ax[1].plot([r["K"] for r in sel], [r["implied_total_vol_model"] for r in sel], marker="o", label=name)
    ax[1].set_xlabel("strike K (S_0 = 1)")
    ax[1].set_ylabel("implied total volatility")
    ax[1].set_title(f"Implied smiles at T = {T}")
    ax[1].legend(fontsize=7)
    for name in dict.fromkeys(r["prior_pair"] for r in atm):
        sel = [r for r in atm if r["prior_pair"] == name]
        ax[2].semilogx([r["T"] for r in sel], [r["Sigma_ATM"] for r in sel], marker="o", label=f"{name}: Sigma_ATM")
        ax[2].axhline(sel[0]["Sigma_ATM_limit"], ls="--", color="grey")
        ax[2].semilogx([r["T"] for r in sel], [r["Sigma_ATM_over_sqrtT"] for r in sel], marker="s", ls=":",
                       label=f"{name}: Sigma_ATM/sqrt(T)")
    ax[2].set_xlabel("maturity T")
    ax[2].set_title("Proposition 3.17: ATM total volatility (dashed: limit)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(results_path("exp6_implied_volatility.png"), dpi=130)
    plt.close(fig)


def main() -> dict:
    err_rows, iv_rows = smile_approximation()
    smiles = prior_pair_smiles()
    atm = atm_decay()
    write_table("exp6_smile_approximation.csv", err_rows)
    write_table("exp6_implied_vols.csv", smiles + iv_rows)
    write_table("exp6_atm_decay.csv", atm)
    make_figure(err_rows, smiles, atm)
    targets = list(dict.fromkeys(r["target"] for r in err_rows))
    by_target = {t: [r["sup_abs_call_error"] for r in err_rows if r["target"] == t] for t in targets}
    last = {n: [r for r in atm if r["prior_pair"] == n][-1] for n in dict.fromkeys(r["prior_pair"] for r in atm)}
    gauss = [r["implied_total_vol_model"] for r in smiles if r["source"] == "gaussian"]
    mix = [r["implied_total_vol_model"] for r in smiles if r["source"] == "three_point_mixture"]
    skew = [r for r in iv_rows if r["source"].endswith("left_skewed_mixture")]
    summary = {
        "sup_error_by_m": by_target,
        "sup_error_decreases_with_m": {t: bool(v[-1] < v[0]) for t, v in by_target.items()},
        "gaussian_implied_vol_range": float(np.ptp(gauss)),
        "mixture_implied_vol_range": float(np.ptp(mix)),
        "skewed_target_implied_vol_low_minus_high_strike": float(skew[0]["implied_total_vol_target"] - skew[-1]["implied_total_vol_target"]),
        "skewed_construction_implied_vol_low_minus_high_strike": float(skew[0]["implied_total_vol_model"] - skew[-1]["implied_total_vol_model"]),
        "atm_limit_gap_at_largest_T": {n: abs(r["Sigma_ATM"] - r["Sigma_ATM_limit"]) for n, r in last.items()},
        "price_minus_c_inf_at_largest_T": {n: r["E_Q_ST_minus_S0_plus_over_S0"] - r["c_inf"] for n, r in last.items()},
        "Sigma_ATM_over_sqrtT_at_largest_T": {n: r["Sigma_ATM_over_sqrtT"] for n, r in last.items()},
    }
    write_json("exp6_summary.json", summary)
    print(summary)
    return summary


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
