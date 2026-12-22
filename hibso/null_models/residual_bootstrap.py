"""Spatial-block residual bootstrap null (Null D)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.triangulation import Mesh
from ..models.hibso_l1 import HiBSOL1Config, HiBSOL1Model


@dataclass
class ResidualBootstrapModel:
    """Cached smooth-null fit & spatial-block partition for fast residual bootstrapping."""

    mu_hat: np.ndarray        # (N, G)
    residuals: np.ndarray     # (N, G)
    blocks: list[np.ndarray]  # non-empty spatial block index arrays
    block_ids: np.ndarray     # (N,) block assignment


def fit_residual_bootstrap(
    mesh: Mesh,
    X: np.ndarray,
    Y: np.ndarray,
    degree: int = 1,
    lam_grad: float = 2e-2,
    n_grid: int = 4,
) -> ResidualBootstrapModel:
    """Fit smooth no-interface spline and partition coordinates into spatial blocks."""
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    cfg = HiBSOL1Config(
        degree=degree,
        lam_grad=(lam_grad if degree == 1 else 0.0),
        lam_bend=(0.0 if degree == 1 else lam_grad),
        alpha0=0.0,
        alpha1=0.0,
        noise_scale=False,
        max_iter=3,
    )
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y2)
    mu_hat, inside = fit.predict(X, snap=True)
    ok = inside & np.all(np.isfinite(mu_hat), axis=1)
    if not np.all(ok):
        mu_hat = np.where(ok[:, None], mu_hat, np.mean(Y2, axis=0, keepdims=True))
    res = Y2 - mu_hat

    ex = np.quantile(X[:, 0], np.linspace(0.0, 1.0, n_grid + 1))
    ey = np.quantile(X[:, 1], np.linspace(0.0, 1.0, n_grid + 1))
    bx = np.clip(np.digitize(X[:, 0], ex[1:-1]), 0, n_grid - 1)
    by = np.clip(np.digitize(X[:, 1], ey[1:-1]), 0, n_grid - 1)
    bids = bx + n_grid * by
    blocks = [np.where(bids == b)[0] for b in np.unique(bids) if np.sum(bids == b) > 0]
    return ResidualBootstrapModel(mu_hat=mu_hat, residuals=res, blocks=blocks, block_ids=bids)


def generate_residual_bootstrap_surrogate(model: ResidualBootstrapModel, seed: int = 0) -> np.ndarray:
    """Resample entire spatial residual blocks (with random sign flip option off) preserving correlation."""
    rng = np.random.default_rng(seed)
    N, G = model.mu_hat.shape
    n_blk = len(model.blocks)
    drawn = np.empty((N, G), dtype=np.float64)
    for b_idx in model.blocks:
        src = model.blocks[int(rng.integers(0, n_blk))]
        take = rng.integers(0, len(src), size=len(b_idx))
        drawn[b_idx] = model.residuals[src[take]]
    return model.mu_hat + drawn

