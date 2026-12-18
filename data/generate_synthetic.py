"""Synthetic inputs of the experiments: libraries of mixing measures and finite exchangeable laws.

No market data is used anywhere in this replication; all inputs are generated here from the parameters of
``src/config.py``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import comb

from src import config
from src.measures import BetaMeasure, DiscreteMeasure, Measure


def likelihood_ratio_ordered_pairs() -> dict[str, tuple[Measure, Measure]]:
    """Named pairs (mu_q, mu_alpha) with mu_alpha dominating mu_q in likelihood-ratio order (Remark 2.11)."""
    atoms = np.array(config.EXP1_TWO_POINT_ATOMS)
    return {
        "Beta(2,2)/Beta(4,2)": (BetaMeasure(*config.EXP1_BETA_Q), BetaMeasure(*config.EXP1_BETA_ALPHA)),
        "Beta(1,1)/Beta(3,1)": (BetaMeasure(1.0, 1.0), BetaMeasure(3.0, 1.0)),
        "Beta(3,1)/Beta(5,1)": (BetaMeasure(3.0, 1.0), BetaMeasure(5.0, 1.0)),
        "TwoPoint(0.4,0.6)": (
            DiscreteMeasure(atoms, config.EXP1_TWO_POINT_W_Q),
            DiscreteMeasure(atoms, config.EXP1_TWO_POINT_W_ALPHA),
        ),
    }


def three_point_pair() -> tuple[Measure, Measure]:
    """Three-point mixtures with non-decreasing weight ratio w'_i / w_i."""
    atoms = np.array([0.3, 0.5, 0.7])
    w = np.array([0.3, 0.4, 0.3])
    wp = w * np.array([0.5, 1.0, 1.5])
    return DiscreteMeasure(atoms, w), DiscreteMeasure(atoms, wp / wp.sum())


def random_beta_pairs(n_pairs: int, rng: np.random.Generator) -> list[tuple[Measure, Measure]]:
    """Beta pairs (Be(a,b), Be(a+c,b)) with c > 0: likelihood ratio x^c is increasing, so mu_alpha dominates mu_q."""
    out = []
    for _ in range(n_pairs):
        a, b = rng.uniform(1.0, 4.0, size=2)
        c = rng.uniform(0.5, 3.0)
        out.append((BetaMeasure(a, b), BetaMeasure(a + c, b)))
    return out


def de_finetti_terminal_law(mu: Measure, n: int) -> np.ndarray:
    """P(K = k) = C(n,k) int x^k (1-x)^{n-k} mu(dx): positive control of Proposition 2.14."""
    k = np.arange(n + 1)
    return comb(n, k) * np.exp(mu.log_moment(k, n - k))


def non_extendable_exchangeable_law(n: int) -> np.ndarray:
    """Exchangeable law of n binary variables with exactly n/2 ones (uniform over arrangements).

    Sampling without replacement from an urn with n/2 balls of each colour is exchangeable but has negative
    correlation, so it is not a mixture of i.i.d. Bernoulli laws (Diaconis-Freedman, finite exchangeable sequences).
    """
    if n % 2:
        raise ValueError("n must be even")
    p = np.zeros(n + 1)
    p[n // 2] = 1.0
    return p


def hypergeometric_exchangeable_law(n: int, red: int, total: int) -> np.ndarray:
    """Law of the number of red balls among n draws without replacement from an urn of ``total`` balls (``red`` red):
    a finite exchangeable sequence that does not extend to a mixture of Bernoulli laws."""
    k = np.arange(n + 1)
    return comb(red, k) * comb(total - red, n - k) / comb(total, n)
