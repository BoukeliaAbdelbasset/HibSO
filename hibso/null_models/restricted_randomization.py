"""Restricted spatial randomization preserving local density / expression strata (Null B)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def generate_restricted_permutation(
    X: np.ndarray,
    Y: np.ndarray,
    n_strata: int = 4,
    mode: str = "density",
    seed: int = 0,
) -> np.ndarray:
    """Permute Y rows strictly inside local-density or spatial-quantile strata.

    Preserves exact marginal distributions and exact cross-gene covariance, while
    constraining exchangeability to matched density/scale groups (does NOT preserve
    fine-scale spatial autocorrelation inside a stratum).
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    squeeze = Y2.ndim == 1
    if squeeze:
        Y2 = Y2[:, None]
    N = X.shape[0]
    assert N >= n_strata * 2

    if mode == "density":
        kk = min(11, N)
        dists, _ = cKDTree(X).query(X, k=kk)
        score = dists[:, -1]
        edges = np.quantile(score, np.linspace(0.0, 1.0, n_strata + 1))
        strata = np.clip(np.digitize(score, edges[1:-1]), 0, n_strata - 1)
    elif mode == "spatial_quadrant":
        mx, my = np.median(X[:, 0]), np.median(X[:, 1])
        strata = (X[:, 0] >= mx).astype(int) + 2 * (X[:, 1] >= my).astype(int)
    else:
        raise ValueError(f"Unknown restricted permutation mode: {mode}")

    perm = np.arange(N)
    for st in np.unique(strata):
        idx = np.where(strata == st)[0]
        if len(idx) > 1:
            perm[idx] = rng.permutation(idx)
    out = Y2[perm]
    return out[:, 0] if squeeze else out

