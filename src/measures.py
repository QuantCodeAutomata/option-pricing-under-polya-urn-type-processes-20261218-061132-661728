"""Mixing measures on [0, 1] and their moments int x^r (1-x)^w mu(dx).

All moments are handled in the log domain so that the moment ratios of
Theorem 2.3 stay accurate for large (r, w).  Every measure exposes

* ``log_moment(r, w)``      -> log int x^r (1-x)^w mu(dx)   (broadcasting arrays)
* ``posterior(r0, w0)``     -> hat-mu(dx) proportional to x^{r0}(1-x)^{w0} mu(dx)  (Theorem 2.6)
* ``expect(f)``             -> int f(x) mu(dx) for a vectorised ``f``
* ``sample(rng, size)``     -> i.i.d. draws from mu (not available for ``DensityMeasure``)
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import integrate
from scipy.special import betaln, logsumexp, roots_jacobi, xlog1py, xlogy

QUAD_EPSABS = 1e-14  # absolute tolerance of scipy.integrate.quad for density measures
QUAD_EPSREL = 1e-13  # relative tolerance of scipy.integrate.quad for density measures
GAUSS_JACOBI_NODES = 160  # nodes of the Gauss-Jacobi rule used by Beta measures (exact for polynomials of degree < 2*nodes)


class Measure:
    """Abstract probability measure on [0, 1]."""

    def log_moment(self, r, w) -> np.ndarray:
        raise NotImplementedError

    def posterior(self, r0: int, w0: int) -> "Measure":
        raise NotImplementedError

    def expect(self, f: Callable[[np.ndarray], np.ndarray]) -> float:
        raise NotImplementedError

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        raise NotImplementedError

    def moment(self, r, w) -> np.ndarray:
        """int x^r (1-x)^w mu(dx) (may underflow for large r+w; prefer ``log_moment``)."""
        return np.exp(self.log_moment(r, w))


class BetaMeasure(Measure):
    """Beta(a, b): closed form int x^r (1-x)^w Be(a,b)(dx) = B(a+r, b+w) / B(a, b)."""

    def __init__(self, a: float, b: float) -> None:
        if a <= 0 or b <= 0:
            raise ValueError("Beta parameters must be positive")
        self.a, self.b = float(a), float(b)

    def log_moment(self, r, w) -> np.ndarray:
        r, w = np.asarray(r, dtype=float), np.asarray(w, dtype=float)
        return betaln(self.a + r, self.b + w) - betaln(self.a, self.b)

    def posterior(self, r0: int, w0: int) -> "BetaMeasure":
        return BetaMeasure(self.a + r0, self.b + w0)

    def expect(self, f: Callable[[np.ndarray], np.ndarray]) -> float:
        # Gauss-Jacobi rule for the weight x^{a-1} (1-x)^{b-1} on [0, 1]
        y, wts = roots_jacobi(GAUSS_JACOBI_NODES, self.b - 1.0, self.a - 1.0)
        x = 0.5 * (1.0 + y)
        log_norm = -(self.a + self.b - 1.0) * np.log(2.0) - betaln(self.a, self.b)
        return float(np.exp(log_norm) * np.sum(wts * f(x)))

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.beta(self.a, self.b, size=size)


class DiscreteMeasure(Measure):
    """Finite mixture of point masses sum_i w_i delta_{xi_i} with atoms in [0, 1]."""

    def __init__(self, atoms, weights) -> None:
        self.atoms = np.asarray(atoms, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        if self.atoms.shape != self.weights.shape or self.atoms.ndim != 1:
            raise ValueError("atoms and weights must be 1-d arrays of equal length")
        if np.any(self.atoms < 0) or np.any(self.atoms > 1):
            raise ValueError("atoms must lie in [0, 1]")
        if np.any(self.weights < 0) or not np.isclose(self.weights.sum(), 1.0):
            raise ValueError("weights must be non-negative and sum to one")

    def log_moment(self, r, w) -> np.ndarray:
        r = np.asarray(r, dtype=float)[..., None]
        w = np.asarray(w, dtype=float)[..., None]
        with np.errstate(divide="ignore"):
            terms = np.log(self.weights) + xlogy(r, self.atoms) + xlog1py(w, -self.atoms)
        return logsumexp(terms, axis=-1)

    def posterior(self, r0: int, w0: int) -> "DiscreteMeasure":
        log_w = np.log(self.weights) + xlogy(r0, self.atoms) + xlog1py(w0, -self.atoms)
        return DiscreteMeasure(self.atoms, np.exp(log_w - logsumexp(log_w)))

    def expect(self, f: Callable[[np.ndarray], np.ndarray]) -> float:
        return float(np.sum(self.weights * f(self.atoms)))

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.choice(self.atoms, size=size, p=self.weights)


class BetaMixtureMeasure(Measure):
    """Finite mixture sum_i w_i Be(a_i, b_i)."""

    def __init__(self, weights, a, b) -> None:
        self.weights = np.asarray(weights, dtype=float)
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        if not (self.weights.shape == self.a.shape == self.b.shape):
            raise ValueError("weights, a, b must have equal shapes")
        if np.any(self.weights <= 0) or not np.isclose(self.weights.sum(), 1.0):
            raise ValueError("weights must be positive and sum to one")

    def log_moment(self, r, w) -> np.ndarray:
        r = np.asarray(r, dtype=float)[..., None]
        w = np.asarray(w, dtype=float)[..., None]
        terms = np.log(self.weights) + betaln(self.a + r, self.b + w) - betaln(self.a, self.b)
        return logsumexp(terms, axis=-1)

    def posterior(self, r0: int, w0: int) -> "BetaMixtureMeasure":
        log_w = np.log(self.weights) + betaln(self.a + r0, self.b + w0) - betaln(self.a, self.b)
        return BetaMixtureMeasure(np.exp(log_w - logsumexp(log_w)), self.a + r0, self.b + w0)

    def expect(self, f: Callable[[np.ndarray], np.ndarray]) -> float:
        return float(sum(wi * BetaMeasure(ai, bi).expect(f) for wi, ai, bi in zip(self.weights, self.a, self.b)))

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        comp = rng.choice(len(self.weights), size=size, p=self.weights)
        return rng.beta(self.a[comp], self.b[comp])


class DensityMeasure(Measure):
    """Measure with a Lebesgue density on [0, 1]; moments by adaptive quadrature (scipy.integrate.quad)."""

    def __init__(self, pdf: Callable[[float], float]) -> None:
        self.pdf = pdf

    def _moment_scalar(self, r: float, w: float) -> float:
        val, _ = integrate.quad(
            lambda x: x**r * (1.0 - x) ** w * self.pdf(x), 0.0, 1.0,
            epsabs=QUAD_EPSABS, epsrel=QUAD_EPSREL, limit=200,
        )
        return val

    def log_moment(self, r, w) -> np.ndarray:
        r, w = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(w, dtype=float))
        out = np.array([np.log(self._moment_scalar(ri, wi)) for ri, wi in zip(r.ravel(), w.ravel())])
        return out.reshape(r.shape)

    def posterior(self, r0: int, w0: int) -> "DensityMeasure":
        norm = self._moment_scalar(r0, w0)
        return DensityMeasure(lambda x: x**r0 * (1.0 - x) ** w0 * self.pdf(x) / norm)

    def expect(self, f: Callable[[np.ndarray], np.ndarray]) -> float:
        val, _ = integrate.quad(
            lambda x: float(f(np.asarray(x))) * self.pdf(x), 0.0, 1.0,
            epsabs=QUAD_EPSABS, epsrel=QUAD_EPSREL, limit=200,
        )
        return val
