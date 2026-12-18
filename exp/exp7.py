"""Functional convergence: Asian and barrier option prices on n-step Polya-urn trees versus the limiting model
(paper Section 3.6, Theorem 3.20, Corollaries 3.21-3.22).

Run: python -m exp.exp7 [--full]
"""

from __future__ import annotations

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.functional import (  # noqa: E402
    continuous_lattice_barrier_price, continuous_path_statistics, discrete_lattice_barrier_price,
    lattice_barrier_index, tree_path_statistics,
)
from src.limit_model import atoms, beta_family_priors  # noqa: E402
from src.measures import BetaMeasure, DiscreteMeasure, Measure  # noqa: E402
from src.reporting import results_path, write_json, write_table  # noqa: E402
from src.simulation import barrier_curve  # noqa: E402
from src.tree import build_tree  # noqa: E402

T = config.T_MATURITY
S0 = config.S0
K = config.EXP7_STRIKE


def call(s: np.ndarray) -> np.ndarray:
    """Call payoff (S - K)_+."""
    return np.maximum(s - K, 0.0)


def digital(s: np.ndarray) -> np.ndarray:
    """Digital payoff 1{S > K}."""
    return (s > K).astype(float)


def mean_se(x: np.ndarray) -> tuple[float, float]:
    """Sample mean and its standard error."""
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def families() -> dict[str, dict]:
    """Beta-family trees (Proposition 3.13) and a finite-mixture pair (Section 3.4.2) with their limiting priors."""
    kappa, delta = config.EXP7_KAPPA, config.EXP7_DELTA
    q, a = beta_family_priors(kappa, delta, T)

    def beta_build(n: int) -> tuple[Measure, Measure]:
        s = delta * np.sqrt(n)
        return BetaMeasure(n * kappa, n * kappa), BetaMeasure(n * kappa + s, n * kappa - s)

    theta = np.asarray(config.EXP7_MIX_THETA)
    w_q = np.asarray(config.EXP7_MIX_W_Q)
    w_a = w_q * np.asarray(config.EXP7_MIX_RATIO)
    w_a = w_a / w_a.sum()

    def mix_build(n: int) -> tuple[Measure, Measure]:
        xi = (1.0 + theta * np.sqrt(T / n)) / 2.0
        return DiscreteMeasure(xi, w_q), DiscreteMeasure(xi, w_a)

    return {"beta": {"build": beta_build, "q": q, "a": a},
            "mixture": {"build": mix_build, "q": atoms(w_q, theta), "a": atoms(w_a, theta)}}


def continuous_reference(fam: dict, n_paths: int, rng: np.random.Generator) -> dict:
    """Continuous-model prices: path simulation (Asian, stock barrier, lattice barrier) and the integral (3.18)."""
    q, a = fam["q"], fam["a"]
    t = np.linspace(0.0, T, config.EXP7_REF_STEPS + 1)
    curves = {B: barrier_curve(q, a, t, S0, B) for B in config.EXP7_STOCK_BARRIERS}
    st = continuous_path_statistics(q, a, T, S0, config.EXP7_REF_STEPS, n_paths, rng, config.EXP7_CHUNK,
                                    config.EXP7_LATTICE_BARRIERS, config.EXP7_STOCK_BARRIERS, curves)
    ref: dict = {"asian_call": mean_se(call(st["asian"])), "european_call": mean_se(call(st["S_T"]))}
    for beta in config.EXP7_LATTICE_BARRIERS:
        ref[f"lat_call_{beta}_mc"] = mean_se(call(st["S_T"]) * st[f"lat_{beta}"])
        ref[f"lat_call_{beta}"] = (continuous_lattice_barrier_price(q, a, T, S0, beta, call), 0.0)
        ref[f"lat_digital_{beta}"] = (continuous_lattice_barrier_price(q, a, T, S0, beta, digital), 0.0)
    for B in config.EXP7_STOCK_BARRIERS:
        ref[f"stk_call_{B}"] = mean_se(call(st["S_T"]) * st[f"stk_{B}"])
    return ref


def discrete_prices(fam: dict, n: int, n_paths: int, rng: np.random.Generator) -> tuple[dict, dict]:
    """n-step tree prices: exact reflection formula (lattice barrier), tree-path simulation (Asian, stock barrier)."""
    mu_q, mu_a = fam["build"](n)
    tree = build_tree(mu_q, mu_a, n, s0=S0)
    st = tree_path_statistics(tree, n_paths, rng, config.EXP7_CHUNK)
    out: dict = {"asian_call": mean_se(call(st["asian"])), "european_call": mean_se(call(st["S_T"]))}
    h = np.sqrt(T / n)
    for beta in config.EXP7_LATTICE_BARRIERS:
        b_n = lattice_barrier_index(beta, h)
        out[f"lat_call_{beta}"] = (discrete_lattice_barrier_price(tree, b_n, call), 0.0)
        out[f"lat_digital_{beta}"] = (discrete_lattice_barrier_price(tree, b_n, digital), 0.0)
        out[f"lat_call_{beta}_mc"] = mean_se(call(st["S_T"]) * (st["max_walk"] < b_n))
    for B in config.EXP7_STOCK_BARRIERS:
        out[f"stk_call_{B}"] = mean_se(call(st["S_T"]) * (st["max_S"] < B))
    return out, st


def run(n_paths: int) -> None:
    """Convergence study for every family and claim; writes tables, summary and figure to results/."""
    rng = np.random.default_rng(config.SEED)
    rows, atom_rows = [], []
    summary: dict = {"n_paths": n_paths, "ref_steps": config.EXP7_REF_STEPS}
    for fname, fam in families().items():
        t0 = time.time()
        ref = continuous_reference(fam, n_paths, rng)
        print(fname, "continuous reference", round(time.time() - t0, 1), "s", flush=True)
        for n in config.EXP7_N_VALUES:
            t0 = time.time()
            disc, st = discrete_prices(fam, n, n_paths, rng)
            for claim, (dv, dse) in disc.items():
                cv, cse = ref[claim]
                noise = float(np.hypot(dse, cse))
                rows.append({"family": fname, "n": n, "claim": claim, "tree_price": dv, "tree_se": dse,
                             "continuous_price": cv, "continuous_se": cse, "abs_diff": abs(dv - cv),
                             "diff_in_se": abs(dv - cv) / noise if noise > 0 else float("nan")})
            if n == config.EXP7_N_VALUES[-1]:
                for B in config.EXP7_STOCK_BARRIERS:
                    for eps in config.EXP7_ATOM_EPS:
                        in_window = (st["max_S"] >= B * (1.0 - eps)) & (st["max_S"] < B)
                        atom_rows.append({"family": fname, "n": n, "B": B, "rel_window": eps,
                                          "prob_max_S_in_window_below_B": float(in_window.mean()),
                                          "prob_max_S_equals_B": float((st["max_S"] == B).mean())})
            print(fname, n, round(time.time() - t0, 1), "s", flush=True)
    write_table("exp7_convergence.csv", rows)
    write_table("exp7_barrier_atom.csv", atom_rows)
    for fname in families():
        for claim in sorted({r["claim"] for r in rows}):
            sel = [r for r in rows if r["family"] == fname and r["claim"] == claim]
            summary[f"{fname}/{claim}"] = {"abs_diff_by_n": [r["abs_diff"] for r in sel],
                                           "continuous_price": sel[0]["continuous_price"],
                                           "continuous_se": sel[0]["continuous_se"]}
    aligned = aligned_lattice_rows()
    write_table("exp7_lattice_aligned.csv", aligned)
    write_json("exp7_summary.json", summary)
    plot(rows)


def aligned_lattice_rows() -> list[dict]:
    """Exact lattice-barrier prices when n is chosen so that beta / h_n is an integer (b_n = beta / h_n, no ceiling)."""
    rows = []
    for fname, fam in families().items():
        for beta in (1.0, 2.0):
            ref = {"call": continuous_lattice_barrier_price(fam["q"], fam["a"], T, S0, beta, call),
                   "digital": continuous_lattice_barrier_price(fam["q"], fam["a"], T, S0, beta, digital)}
            for b in config.EXP7_ALIGNED_B:
                n = int(round(T * b * b / beta ** 2))
                assert abs(beta / np.sqrt(T / n) - b) < 1e-9, "n must align the barrier with the lattice"
                tree = build_tree(*fam["build"](n), n, s0=S0)
                for name, payoff in (("call", call), ("digital", digital)):
                    price = discrete_lattice_barrier_price(tree, b, payoff)
                    rows.append({"family": fname, "beta": beta, "b_n": b, "n": n, "payoff": name, "tree_price": price,
                                 "continuous_price": ref[name], "abs_diff": abs(price - ref[name])})
    return rows


def plot(rows: list[dict]) -> None:
    """Log-log plot of |tree - continuous| against n for the deterministic (non-Monte-Carlo) discrete prices."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, fname in zip(axes, ("beta", "mixture")):
        claims = sorted({r["claim"] for r in rows if r["family"] == fname and r["claim"].startswith(("lat_call_0", "lat_digital"))
                         and not r["claim"].endswith("_mc")})
        for claim in claims:
            sel = [r for r in rows if r["family"] == fname and r["claim"] == claim]
            ax.loglog([r["n"] for r in sel], [max(r["abs_diff"], 1e-8) for r in sel], "o-", label=claim)
        ax.set_title(f"{fname} family: exact lattice-barrier price, |tree - integral (3.18)|")
        ax.set_xlabel("n")
    axes[0].set_ylabel("absolute price difference")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(results_path("exp7_convergence.png"), dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper-configuration number of paths")
    args = ap.parse_args()
    run(config.EXP7_PATHS_PAPER if args.full else config.EXP7_PATHS_RUN)


if __name__ == "__main__":
    main()
