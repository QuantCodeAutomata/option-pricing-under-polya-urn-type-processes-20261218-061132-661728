"""Scaling limit II: the continuous-time local volatility model (paper Section 3.3; Propositions 3.8, 3.10, 3.11,
3.13, 3.14 and eq. (3.12), (3.14)).

Checks, all on simulated paths of X_t = B_t + theta t under Q (or under a physical prior nu_P):
martingale property of S_t = S_0 Lambda(t, X_t), quadratic variation = int sigma^2 ds, volatility = m_alpha - m_q,
market price of risk = m_P - m_q (Girsanov), Bayesian learning S_t = S_0 E^Q[g(theta)|F_t] and S_t -> S_0 g(theta),
covariance formula (3.12), and the local-volatility repricing of European calls (Proposition 3.14, Corollary 3.6).

Run: python -m exp.exp5 [--full]
"""

from __future__ import annotations

import argparse
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.limit_model import (  # noqa: E402
    Prior, atoms, gaussian, limit_call_price, log_H, log_Lambda, post_mean, post_var, posterior_expectation, sigma,
)
from src.reporting import results_path, write_json, write_table  # noqa: E402
from src.simulation import chunks, invert_lambda, simulate_x, stock_paths, time_grid  # noqa: E402

T = config.T_MATURITY
S0 = config.S0


def prior_pairs() -> dict[str, tuple[Prior, Prior]]:
    """(nu_q, nu_alpha) pairs: Gaussian (Beta limit), finite point-mass mixture, Takaoka contrast nu_q = delta_0."""
    w_q = np.asarray(config.EXP5_MIX_W_Q)
    w_a = np.asarray(config.EXP5_MIX_RATIO) * w_q
    w_a = w_a / w_a.sum()
    th = np.asarray(config.EXP5_MIX_THETA)
    m_a, v_a = config.EXP5_TAK_ALPHA
    return {
        "gaussian": (gaussian(0.0, config.EXP5_V), gaussian(config.EXP5_M, config.EXP5_V)),
        "point_mass_mixture": (atoms(w_q, th), atoms(w_a, th)),
        "takaoka": (atoms([1.0], [0.0]), gaussian(m_a, v_a)),
    }


def stats_z(x: np.ndarray, target: float) -> tuple[float, float]:
    """Sample mean and z-score of the mean against ``target``."""
    se = x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float((x.mean() - target) / se)


def dynamics_checks(name: str, q: Prior, a: Prior, n_paths: int, n_steps: int, rng: np.random.Generator) -> dict:
    """Martingale, quadratic variation and sigma = m_alpha - m_q = d_x log Lambda under Q."""
    t = time_grid(T, n_steps)
    dt = T / n_steps
    snap = [n_steps // 4, n_steps // 2, n_steps]
    sums = {i: [] for i in snap}
    qv_ratio, qv_rel_rms, fd_err = [], [], 0.0
    for size in chunks(n_paths, config.EXP5_CHUNK):
        _, X = simulate_x(q, T, n_steps, size, rng)
        S = stock_paths(q, a, t, X, S0)
        for i in snap:
            sums[i].append(S[:, i])
        sig = sigma(q, a, t[None, :-1], X[:, :-1])
        qv = np.sum(np.diff(np.log(S), axis=1) ** 2, axis=1)
        iv = np.sum(sig**2, axis=1) * dt
        qv_ratio.append(qv.sum() / iv.sum())
        qv_rel_rms.append(np.sqrt(np.mean((qv - iv) ** 2)) / iv.mean())
        h = 1e-5
        fd = (log_Lambda(q, a, t[None, :-1], X[:, :-1] + h) - log_Lambda(q, a, t[None, :-1], X[:, :-1] - h)) / (2 * h)
        fd_err = max(fd_err, float(np.abs(fd - sig).max()))
    out = {"case": name, "n_paths": n_paths, "n_steps": n_steps}
    for i in snap:
        mean, z = stats_z(np.concatenate(sums[i]), S0)
        out[f"E_S_t={t[i]:.2f}"], out[f"z_t={t[i]:.2f}"] = mean, z
    out["qv_over_int_sigma2"] = float(np.mean(qv_ratio))
    out["qv_vs_int_sigma2_rel_rms"] = float(np.mean(qv_rel_rms))
    out["max_abs_sigma_vs_dlogLambda_dx"] = fd_err
    return out


def girsanov_checks(name: str, q: Prior, a: Prior, p: Prior, n_paths: int, n_steps: int, rng: np.random.Generator) -> dict:
    """Under P: dQ/dP = H_q/H_P, lambda = m_P - m_q, dS = sigma S (lambda dt + dW^P) (Proposition 3.10)."""
    t = time_grid(T, n_steps)
    dt = T / n_steps
    lr_mean, lr_S, girs_err, ito_err, lam_err = [], [], [], [], 0.0
    for size in chunks(n_paths, config.EXP5_CHUNK):
        _, X = simulate_x(p, T, n_steps, size, rng)
        tl, Xl = t[None, :-1], X[:, :-1]
        m_p, m_q = post_mean(p, tl, Xl), post_mean(q, tl, Xl)
        lam = m_p - m_q
        h = 1e-5
        lam_fd = (log_H(p, tl, Xl + h) - log_H(q, tl, Xl + h) - log_H(p, tl, Xl - h) + log_H(q, tl, Xl - h)) / (2 * h)
        lam_err = max(lam_err, float(np.abs(lam - lam_fd).max()))
        dW = np.diff(X, axis=1) - m_p * dt
        log_lr = log_H(q, T, X[:, -1]) - log_H(p, T, X[:, -1])
        girs = -np.sum(lam * dW, axis=1) - 0.5 * np.sum(lam**2, axis=1) * dt
        sig = sigma(q, a, tl, Xl)
        log_s = log_Lambda(q, a, T, X[:, -1])
        ito = np.sum(sig * dW, axis=1) + np.sum(sig * lam - 0.5 * sig**2, axis=1) * dt
        lr = np.exp(log_lr)
        lr_mean.append(lr)
        lr_S.append(lr * S0 * np.exp(log_s))
        girs_err.append(np.abs(log_lr - girs))
        ito_err.append(np.abs(log_s - ito))
    lr_all, lrs_all = np.concatenate(lr_mean), np.concatenate(lr_S)
    ge, ie = np.concatenate(girs_err), np.concatenate(ito_err)
    m1, z1 = stats_z(lr_all, 1.0)
    m2, z2 = stats_z(lrs_all, S0)
    return {
        "case": name, "n_paths": n_paths, "n_steps": n_steps, "max_abs_lambda_vs_dx_log_Hp_over_Hq": lam_err,
        "E_P_dQdP": m1, "z_E_P_dQdP": z1, "E_P_dQdP_times_S_T": m2, "z_E_P_dQdP_times_S_T": z2,
        "girsanov_log_density_mean_abs_err": float(ge.mean()), "girsanov_log_density_median_abs_err": float(np.median(ge)),
        "ito_log_S_mean_abs_err": float(ie.mean()), "ito_log_S_median_abs_err": float(np.median(ie)),
    }


def g_function(q: Prior, a: Prior) -> Callable[[np.ndarray], np.ndarray]:
    """g = d nu_alpha / d nu_q: Gaussian pair with common variance, or point masses on common atoms (Proposition 3.11)."""
    if q.v[0] > 0:
        v, m = float(q.v[0]), float(a.a[0] - q.a[0])
        return lambda th: np.exp(m * (th - q.a[0]) / v - m**2 / (2 * v) + 0 * th)
    ratio = a.w / q.w
    return lambda th: ratio[np.argmin(np.abs(th[..., None] - q.a), axis=-1)]


def learning_checks(name: str, q: Prior, a: Prior, n_paths: int, rng: np.random.Generator) -> tuple[dict, list[dict]]:
    """S_t = S_0 E^Q[g|F_t], sigma = Cov^Q(theta, g|F_t) / E^Q[g|F_t] (3.12) and S_t -> S_0 g(theta) as t grows."""
    g = g_function(q, a)
    times = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, config.EXP5_LEARNING_HORIZON])
    theta = q.sample(rng, n_paths)
    X = np.cumsum(np.sqrt(np.diff(np.concatenate([[0.0], times])))[None, :] * rng.standard_normal((n_paths, len(times)))
                  + theta[:, None] * np.diff(np.concatenate([[0.0], times]))[None, :], axis=1)
    rows = []
    for j, tj in enumerate(times):
        x = X[:, j]
        s_ratio = np.exp(log_Lambda(q, a, tj, x))
        e_g = posterior_expectation(q, tj, x, g)
        e_tg = posterior_expectation(q, tj, x, lambda th: th * g(th))
        cov = e_tg - post_mean(q, tj, x) * e_g
        sig = sigma(q, a, tj, x)
        g_true = g(theta)
        rows.append({
            "case": name, "t": float(tj),
            "max_abs_S_over_S0_minus_E_g": float(np.abs(s_ratio - e_g).max()),
            "max_abs_sigma_minus_cov_over_Eg": float(np.abs(sig - cov / e_g).max()),
            "mean_abs_S_over_S0_minus_g_theta": float(np.mean(np.abs(s_ratio - g_true))),
            "mean_g_theta": float(g_true.mean()),
            "mean_post_var": float(np.mean(post_var(q, tj, x))),
            "mean_sigma": float(sig.mean()),
        })
    summary = {"case": name, "L1_error_first_t": rows[0]["mean_abs_S_over_S0_minus_g_theta"],
               "L1_error_last_t": rows[-1]["mean_abs_S_over_S0_minus_g_theta"], "last_t": float(times[-1])}
    return summary, rows


def gaussian_kalman_check(q: Prior, a: Prior) -> dict:
    """Gaussian pair: sigma(t) = m / (1 + v t) = (m/v) Var(theta|F_t), Var = v / (1 + v t), decreasing in t (Proposition 3.13)."""
    v, m = float(q.v[0]), float(a.a[0] - q.a[0])
    t = np.linspace(0.0, 50.0, 501)
    x = np.linspace(-5.0, 5.0, 11)[:, None]
    sig = sigma(q, a, t[None, :], x)
    var = post_var(q, t[None, :], x)
    return {
        "max_abs_sigma_vs_m_over_1_plus_vt": float(np.abs(sig - m / (1 + v * t)[None, :]).max()),
        "max_abs_sigma_vs_m_over_v_times_post_var": float(np.abs(sig - m / v * var).max()),
        "max_abs_post_var_vs_v_over_1_plus_vt": float(np.abs(var - v / (1 + v * t)[None, :]).max()),
        "sigma_strictly_decreasing_in_t": bool(np.all(np.diff(sig[0]) < 0)),
        "sigma_state_independent": bool(np.ptp(sig, axis=0).max() < 1e-10),
    }


def local_vol_surface(q: Prior, a: Prior, n_t: int, n_s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sigma_loc(t, s) = sigma(t, psi(t, s)) on a grid; s spans the interior of the range S_0 [min, max] w'_i/w_i."""
    ratio = a.w / q.w
    s_grid = S0 * np.linspace(ratio.min() * 1.0005, ratio.max() * 0.9995, n_s)
    t_grid = np.linspace(0.0, T, n_t)
    surf = np.empty((n_t, n_s))
    for i, ti in enumerate(t_grid):
        psi = invert_lambda(q, a, ti, s_grid / S0)
        surf[i] = sigma(q, a, ti, psi)
    return t_grid, s_grid, surf


def local_vol_repricing(q: Prior, a: Prior, n_paths: int, n_steps: int, rng: np.random.Generator) -> tuple[list[dict], tuple]:
    """Euler simulation of dS = sigma_loc(t, S) S dW under Q versus the closed-form prices of Corollary 3.6."""
    t_grid, s_grid, surf = local_vol_surface(q, a, n_steps, 800)
    dt = T / (n_steps - 1)
    strikes = config.EXP4_STRIKES
    payoff = {K: [] for K in strikes}
    for size in chunks(n_paths, config.EXP5_CHUNK):
        S = np.full(size, S0)
        for i in range(n_steps - 1):
            sig = np.interp(S, s_grid, surf[i])
            S = S * (1.0 + sig * np.sqrt(dt) * rng.standard_normal(size))
            S = np.clip(S, s_grid[0], s_grid[-1])
        for K in strikes:
            payoff[K].append(np.maximum(S - K, 0.0))
    rows = []
    for K in strikes:
        pay = np.concatenate(payoff[K])
        mc, se = float(pay.mean()), float(pay.std(ddof=1) / np.sqrt(len(pay)))
        ref = limit_call_price(q, a, T, K, S0)
        rows.append({"K": K, "local_vol_mc": mc, "mc_se": se, "closed_form_cor36": ref, "abs_err": abs(mc - ref), "z": (mc - ref) / se})
    return rows, (t_grid, s_grid, surf)


def make_figures(surf: tuple, learn_rows: list[dict]) -> None:
    """Static figures: sigma_loc surface and learning convergence."""
    t_grid, s_grid, sf = surf
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    im = ax[0].pcolormesh(s_grid, t_grid, sf, shading="auto")
    ax[0].set_xlabel("stock price s")
    ax[0].set_ylabel("time t")
    ax[0].set_title("Local volatility sigma_loc(t, s), point-mass mixture priors")
    fig.colorbar(im, ax=ax[0], label="sigma_loc")
    lt = [r["t"] for r in learn_rows if r["case"] == "gaussian"]
    for case in ("gaussian", "point_mass_mixture"):
        ax[1].loglog(lt, [r["mean_abs_S_over_S0_minus_g_theta"] for r in learn_rows if r["case"] == case], marker="o", label=case)
    ax[1].set_xlabel("time t")
    ax[1].set_ylabel("E|S_t/S_0 - g(theta)|")
    ax[1].set_title("Learning: S_t -> S_0 g(theta)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(results_path("exp5_local_vol_and_learning.png"), dpi=130)
    plt.close(fig)


def main(full: bool = False) -> dict:
    n_paths = config.EXP5_PATHS_PAPER if full else config.EXP5_PATHS_RUN
    n_steps = config.EXP5_STEPS_PAPER if full else config.EXP5_STEPS_RUN
    lv_paths = config.EXP5_LOCVOL_PATHS_PAPER if full else config.EXP5_LOCVOL_PATHS_RUN
    rng = np.random.default_rng(config.SEED)
    pairs = prior_pairs()
    phys = {"gaussian": gaussian(config.EXP5_PHYS_MEAN, config.EXP5_PHYS_VAR),
            "point_mass_mixture": atoms([0.2, 0.3, 0.5], list(config.EXP5_MIX_THETA))}

    dyn = [dynamics_checks(k, q, a, n_paths, n_steps, rng) for k, (q, a) in pairs.items()]
    write_table("exp5_dynamics.csv", dyn)
    girs = [girsanov_checks(k, *pairs[k], phys[k], n_paths, n_steps, rng) for k in phys]
    write_table("exp5_market_price_of_risk.csv", girs)
    learn_sum, learn_rows = [], []
    for k in ("gaussian", "point_mass_mixture"):
        s, r = learning_checks(k, *pairs[k], 20_000, rng)
        learn_sum.append(s)
        learn_rows += r
    write_table("exp5_learning.csv", learn_rows)
    kalman = gaussian_kalman_check(*pairs["gaussian"])
    lv_rows, surf = local_vol_repricing(*pairs["point_mass_mixture"], lv_paths, config.EXP5_LOCVOL_STEPS, rng)
    write_table("exp5_local_vol_repricing.csv", lv_rows)
    make_figures(surf, learn_rows)

    summary = {
        "n_paths": n_paths, "n_steps": n_steps, "local_vol_paths": lv_paths,
        "max_abs_z_martingale": max(abs(v) for r in dyn for k, v in r.items() if k.startswith("z_t=")),
        "qv_over_int_sigma2": {r["case"]: r["qv_over_int_sigma2"] for r in dyn},
        "max_abs_sigma_vs_dlogLambda_dx": max(r["max_abs_sigma_vs_dlogLambda_dx"] for r in dyn),
        "market_price_of_risk": {r["case"]: {k: v for k, v in r.items() if k != "case"} for r in girs},
        "learning": learn_sum,
        "max_abs_cov_formula_error": max(r["max_abs_sigma_minus_cov_over_Eg"] for r in learn_rows),
        "max_abs_S_equals_posterior_E_g_error": max(r["max_abs_S_over_S0_minus_E_g"] for r in learn_rows),
        "kalman": kalman,
        "local_vol_max_abs_z": max(abs(r["z"]) for r in lv_rows),
        "local_vol_max_abs_err": max(r["abs_err"] for r in lv_rows),
    }
    write_json("exp5_summary.json", summary)
    print(summary)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", action="store_true", help="use the paper-scale configuration")
    main(ap.parse_args().full)
