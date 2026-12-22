"""Projection onto the hierarchical gate set and a generic projected-gradient QP solver.

The per-edge feasible set for the pair ``(g0, g1) = (gamma^(0), gamma^(1))`` is

    T = { 0 <= g1 <= g0 <= 1 },

a triangle with vertices (g0, g1) = (0,0), (1,0), (1,1).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def project_hier(g0: np.ndarray, g1: np.ndarray):
    """Exact Euclidean projection of (g0, g1) (arrays) onto T = {0<=g1<=g0<=1}."""
    P = np.stack([g0, g1], -1).astype(float)
    V = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    inside = (P[..., 1] >= 0) & (P[..., 1] <= P[..., 0]) & (P[..., 0] <= 1)
    best = P.copy()
    bestd = np.full(P.shape[:-1], np.inf)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ab = V[b] - V[a]
        t = np.clip(((P - V[a]) @ ab) / (ab @ ab), 0.0, 1.0)
        cand = V[a] + t[..., None] * ab
        dd = np.sum((cand - P) ** 2, -1)
        upd = dd < bestd
        best = np.where(upd[..., None], cand, best)
        bestd = np.where(upd, dd, bestd)
    out = np.where(inside[..., None], P, best)
    return out[..., 0], out[..., 1]


def projected_gradient_qp(grad_fn, g0, g1, lipschitz: float, max_iter: int = 20000, tol: float = 1e-10):
    """FISTA with exact projection onto T (separable over edges) for a smooth convex objective.

    ``grad_fn(g0, g1) -> (dg0, dg1)``. Returns ``(g0, g1, n_iter)``.
    """
    x0, x1 = g0.copy(), g1.copy()
    y0, y1 = x0.copy(), x1.copy()
    t = 1.0
    step = 1.0 / lipschitz
    for it in range(1, max_iter + 1):
        d0, d1 = grad_fn(y0, y1)
        n0, n1 = project_hier(y0 - step * d0, y1 - step * d1)
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y0 = n0 + ((t - 1) / tn) * (n0 - x0)
        y1 = n1 + ((t - 1) / tn) * (n1 - x1)
        res = max(np.abs(n0 - x0).max(), np.abs(n1 - x1).max())
        x0, x1, t = n0, n1, tn
        if res < tol * step:
            break
    return x0, x1, it


def graph_laplacian(n: int, pairs: np.ndarray, weights: np.ndarray) -> sp.csr_matrix:
    if len(pairs) == 0:
        return sp.csr_matrix((n, n))
    W = sp.coo_matrix((np.r_[weights, weights], (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), shape=(n, n)).tocsr()
    return sp.diags(np.asarray(W.sum(1)).ravel()) - W
