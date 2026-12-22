"""Observation models: Gaussian (point or footprint operator) and negative binomial (counts).

All models expose the *data term* of the penalised objective in a common form

    D(C) = scale * sum_{i,g} rho_{ig}(eta_ig),   eta = B C   (N x G),

with ``rho`` = squared error (Gaussian) or twice the negative-binomial negative log-likelihood (NB2,
log link, library-size offset), so that both are "deviance-like" and share the same regularisation scale.
The operator ``B`` is either a point-evaluation matrix (Model A) or a measurement-footprint operator
(Model B); both are built in :mod:`hibso.splines.evaluation`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.special import gammaln


@dataclass
class GaussianObs:
    B: sp.csr_matrix  # (N, ndof)
    Y: np.ndarray  # (N, G)
    w: np.ndarray | None = None  # optional per-observation precision weights
    kind: str = "gaussian"

    def __post_init__(self):
        self.Y = np.asarray(self.Y, float)
        if self.Y.ndim == 1:
            self.Y = self.Y[:, None]
        self.N, self.G = self.Y.shape
        self.w = np.ones(self.N) if self.w is None else np.asarray(self.w, float)

    def prior_mean(self) -> np.ndarray:
        return np.average(self.Y, axis=0, weights=self.w)

    def value(self, eta: np.ndarray) -> np.ndarray:
        """Per-channel sum of squared errors (G,)."""
        return np.sum(self.w[:, None] * (self.Y - eta) ** 2, axis=0)

    def working(self, eta: np.ndarray):
        """Return (r (N,G), W (N,G)) such that gradient wrt eta is -2 r and Fisher info 2 W."""
        return self.w[:, None] * (self.Y - eta), np.broadcast_to(self.w[:, None], self.Y.shape)

    constant_weights = True


@dataclass
class NBObs:
    """NB2: Var = mu + mu^2/phi, mu_ig = s_i exp(eta_ig); log link; ``offset`` = log library size."""

    B: sp.csr_matrix
    Y: np.ndarray  # raw counts (N, G)
    offset: np.ndarray  # (N,) log size factors
    phi: np.ndarray  # (G,) dispersion (inverse overdispersion)
    kind: str = "nb"

    def __post_init__(self):
        self.Y = np.asarray(self.Y, float)
        if self.Y.ndim == 1:
            self.Y = self.Y[:, None]
        self.N, self.G = self.Y.shape
        self.offset = np.asarray(self.offset, float)
        self.phi = np.broadcast_to(np.asarray(self.phi, float), (self.G,)).copy()
        if np.any(self.Y < 0) or not np.allclose(self.Y, np.round(self.Y)):
            raise ValueError("NB model requires non-negative integer raw counts")

    constant_weights = False

    def prior_mean(self) -> np.ndarray:
        s = np.exp(self.offset)
        return np.log(np.maximum(self.Y.sum(0) / s.sum(), 1e-8))

    def value(self, eta: np.ndarray) -> np.ndarray:
        """2 x NLL per channel (G,)."""
        eta = np.clip(eta, -30, 30)
        mu = np.exp(self.offset[:, None] + eta)
        y, phi = self.Y, self.phi[None, :]
        ll = (gammaln(y + phi) - gammaln(phi) - gammaln(y + 1) + phi * np.log(phi / (phi + mu))
              + y * np.log(mu / (phi + mu)))
        return -2.0 * ll.sum(0)

    def working(self, eta: np.ndarray):
        eta = np.clip(eta, -30, 30)
        mu = np.exp(self.offset[:, None] + eta)
        phi = self.phi[None, :]
        r = (self.Y - mu) * phi / (phi + mu)  # d(-ll)/d eta = -r
        W = mu * phi / (phi + mu)  # Fisher information
        return r, W

    def update_dispersion(self, eta: np.ndarray, lo=1e-2, hi=1e4):
        """Method-of-moments dispersion per gene given current means (no test data involved)."""
        mu = np.exp(self.offset[:, None] + np.clip(eta, -30, 30))
        num = np.sum(mu**2, 0)
        den = np.sum((self.Y - mu) ** 2 - mu, 0)
        phi = np.where(den > 1e-9, num / np.maximum(den, 1e-9), hi)
        self.phi = np.clip(phi, lo, hi)
