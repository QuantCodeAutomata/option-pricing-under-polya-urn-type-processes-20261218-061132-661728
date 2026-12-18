"""Generalised Polya-urn binomial tree (paper Section 2).

Given two mixing measures (mu_q, mu_alpha) on [0, 1] the tree is built from moment ratios
(Theorem 2.3, eqs. (2.9)-(2.10)), the factors u = alpha/q, d = (1-alpha)/(1-q) (eq. (2.6), (2.8)) and the
node prices s(r, w) of Theorem 2.7, eq. (2.26).  All arrays are indexed by the absolute urn state [r, w].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.measures import Measure


@dataclass
class Tree:
    """Tree quantities on the lattice r, w >= 0; valid for r + w <= r0 + w0 + depth."""

    mu_q: Measure
    mu_alpha: Measure
    depth: int  # number of trading dates T after the initial state
    r0: int  # initial number of up-moves R_0
    w0: int  # initial number of down-moves W_0
    s0: float  # initial stock price S_0 = s(R_0, W_0)
    log_mom_q: np.ndarray  # log int x^r (1-x)^w mu_q(dx), shape (M, M)
    log_mom_a: np.ndarray  # same for mu_alpha
    q: np.ndarray  # eq. (2.9), shape (M-1, M-1)
    qbar: np.ndarray  # 1 - q as a moment ratio, eq. (2.12)
    alpha: np.ndarray  # eq. (2.10)
    alphabar: np.ndarray  # 1 - alpha as a moment ratio
    u: np.ndarray  # alpha / q
    d: np.ndarray  # (1 - alpha) / (1 - q)
    log_s: np.ndarray  # log s(r, w), eq. (2.26), shape (M, M)

    @property
    def n_max(self) -> int:
        """Largest r + w of a node of the tree."""
        return self.r0 + self.w0 + self.depth


def build_tree(mu_q: Measure, mu_alpha: Measure, depth: int, s0: float = 100.0, r0: int = 0, w0: int = 0) -> Tree:
    """Construct the tree of Theorem 2.3 / 2.7 with ``depth`` steps starting from urn state (r0, w0)."""
    if depth < 1 or s0 <= 0 or r0 < 0 or w0 < 0:
        raise ValueError("need depth >= 1, s0 > 0, r0 >= 0, w0 >= 0")
    m = r0 + w0 + depth + 2
    rr, ww = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    lq = mu_q.log_moment(rr, ww)
    la = mu_alpha.log_moment(rr, ww)
    sl = (slice(0, m - 1), slice(0, m - 1))
    q = np.exp(lq[1:, :-1] - lq[:-1, :-1])  # (2.9)
    qbar = np.exp(lq[:-1, 1:] - lq[:-1, :-1])  # (2.12)
    alpha = np.exp(la[1:, :-1] - la[:-1, :-1])  # (2.10)
    alphabar = np.exp(la[:-1, 1:] - la[:-1, :-1])
    u = alpha / q
    d = alphabar / qbar  # (1-alpha)/(1-q) in moment form, cf. proof of Theorem 2.7
    log_s = np.log(s0) + (la - lq) - (la[r0, w0] - lq[r0, w0])  # (2.26)
    assert q[sl].shape == (m - 1, m - 1)
    return Tree(mu_q, mu_alpha, depth, r0, w0, float(s0), lq, la, q, qbar, alpha, alphabar, u, d, log_s)


def terminal_nodes(tree: Tree) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Terminal nodes (k, R_0 + k, W_0 + T - k), k = 0..T."""
    k = np.arange(tree.depth + 1)
    return k, tree.r0 + k, tree.w0 + tree.depth - k


def terminal_prices(tree: Tree) -> np.ndarray:
    """Stock prices s(R_0 + k, W_0 + T - k) at maturity, k = 0..T."""
    _, r, w = terminal_nodes(tree)
    return np.exp(tree.log_s[r, w])


def backward_induction(tree: Tree, terminal_payoff: np.ndarray) -> float:
    """Price by V(r,w) = q V(r+1,w) + (1-q) V(r,w+1), starting from payoffs at nodes (R_0+k, W_0+T-k)."""
    v = np.asarray(terminal_payoff, dtype=float)
    if v.shape != (tree.depth + 1,):
        raise ValueError("terminal_payoff must have length depth + 1")
    for t in range(tree.depth - 1, -1, -1):
        k = np.arange(t + 1)
        r, w = tree.r0 + k, tree.w0 + t - k
        v = tree.q[r, w] * v[1 : t + 2] + tree.qbar[r, w] * v[: t + 1]
    return float(v[0])


def lattice_residuals(tree: Tree) -> dict[str, float]:
    """Maximum absolute residuals of the paper's identities over all nodes with r + w <= n_max - 1."""
    n = tree.n_max
    r, w = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    mask = (r + w) <= n - 1
    r, w = r[mask], w[mask]
    q, a, u, d = tree.q, tree.alpha, tree.u, tree.d
    res = {
        "recombination_2_3": np.abs(u[r, w] * d[r + 1, w] - d[r, w] * u[r, w + 1]),
        "exchangeability_q_2_5": np.abs(q[r, w] * (1 - q[r + 1, w]) - (1 - q[r, w]) * q[r, w + 1]),
        "exchangeability_alpha_2_7": np.abs(a[r, w] * (1 - a[r + 1, w]) - (1 - a[r, w]) * a[r, w + 1]),
        "risk_neutral_2_4": np.abs(q[r, w] * (u[r, w] - d[r, w]) - (1 - d[r, w])),  # (2.4) cleared of the division by u - d
        "q_plus_qbar_minus_1": np.abs(q[r, w] + tree.qbar[r, w] - 1),
        "alpha_plus_alphabar_minus_1": np.abs(a[r, w] + tree.alphabar[r, w] - 1),
        "martingale_one_step": np.abs(q[r, w] * u[r, w] + (1 - q[r, w]) * d[r, w] - 1),
        "alpha_equals_u_q": np.abs(a[r, w] - u[r, w] * q[r, w]),
    }
    out = {k: float(v.max()) for k, v in res.items()}
    out["min_q"] = float(q[r, w].min())
    out["max_q"] = float(q[r, w].max())
    out["min_d"] = float(d[r, w].min())
    out["max_u_minus_1_min"] = float((u[r, w] - 1).min())  # smallest u - 1 (must be > 0)
    out["max_d"] = float(d[r, w].max())  # largest d (must be < 1)
    out["min_alpha_minus_q"] = float((a[r, w] - q[r, w]).min())  # Remark 2.11: must be > 0
    return out


def path_independence_residuals(tree: Tree) -> dict[str, float]:
    """Compare s(r,w) of (2.26) with products of u/d factors along the two extreme lattice paths.

    The node price reached from the up-predecessor and from the down-predecessor (dynamic programming over all
    paths) must coincide with each other and with the closed form (recombination).
    """
    n = tree.n_max
    ls = np.full((n + 1, n + 1), np.nan)
    ls[tree.r0, tree.w0] = np.log(tree.s0)
    max_gap = 0.0
    for t in range(tree.r0 + tree.w0 + 1, n + 1):
        for r in range(max(tree.r0, 0), min(t, n) + 1):
            w = t - r
            if w < tree.w0:
                continue
            cands = []
            if r - 1 >= tree.r0:
                cands.append(ls[r - 1, w] + np.log(tree.u[r - 1, w]))
            if w - 1 >= tree.w0:
                cands.append(ls[r, w - 1] + np.log(tree.d[r, w - 1]))
            if len(cands) == 2:
                max_gap = max(max_gap, abs(cands[0] - cands[1]))
            ls[r, w] = cands[0]
    valid = ~np.isnan(ls)
    closed = tree.log_s[: n + 1, : n + 1]
    return {
        "up_vs_down_predecessor_log": float(max_gap),
        "closed_form_vs_pathwise_log": float(np.max(np.abs(ls[valid] - closed[valid]))),
    }


def enumerate_paths(depth: int) -> np.ndarray:
    """All 2^depth up/down paths as an int8 array of shape (2^depth, depth); 1 = up-move (Delta R = 1)."""
    if not 1 <= depth <= 24:
        raise ValueError("depth must lie in 1..24 for exhaustive enumeration")
    idx = np.arange(2**depth, dtype=np.int64)
    return ((idx[:, None] >> np.arange(depth - 1, -1, -1)) & 1).astype(np.int8)


def path_probabilities(tree: Tree, eps: np.ndarray, under_alpha: bool = False) -> np.ndarray:
    """Probability of each path under Q (product of q along the path) or under Q^alpha (product of alpha)."""
    q = tree.alpha if under_alpha else tree.q
    qbar = tree.alphabar if under_alpha else tree.qbar
    r = np.full(eps.shape[0], tree.r0)
    w = np.full(eps.shape[0], tree.w0)
    prob = np.ones(eps.shape[0])
    for t in range(eps.shape[1]):
        up = eps[:, t] == 1
        prob *= np.where(up, q[r, w], qbar[r, w])
        r = r + up
        w = w + (~up)
    return prob


def path_prices(tree: Tree, eps: np.ndarray) -> np.ndarray:
    """Terminal stock price from explicit multiplication of u / d factors along each path."""
    r = np.full(eps.shape[0], tree.r0)
    w = np.full(eps.shape[0], tree.w0)
    log_price = np.full(eps.shape[0], np.log(tree.s0))
    for t in range(eps.shape[1]):
        up = eps[:, t] == 1
        log_price += np.where(up, np.log(tree.u[r, w]), np.log(tree.d[r, w]))
        r = r + up
        w = w + (~up)
    return np.exp(log_price)
