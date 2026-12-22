"""Evaluation (observation) matrices B for piecewise Bernstein-Bezier fields.

Local-to-global coefficient mapping
-----------------------------------
The space is the *fully discontinuous* piecewise-polynomial space
``P_d(T)^M`` (a ``C^{-1}`` spline space / broken space). The coefficient of Bezier index ``a``
(see ``bernstein.multi_indices``) on triangle ``t`` has global index ``t * n_loc + a``. Continuity
across edges is not hard-wired; it is *regularised* by the jump operators in ``continuity.py``.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import bernstein as bz
from ..geometry.triangulation import Mesh


def dof_count(mesh: Mesh, d: int) -> int:
    return mesh.n_tris * bz.n_local(d)


def point_matrix(mesh: Mesh, X: np.ndarray, d: int, snap: bool = False):
    """Sparse evaluation matrix ``B`` (N x ndof) with ``(B c)_i = f(x_i)``.

    Returns ``(B, inside)`` where ``inside[i]`` is False when ``x_i`` is not in any triangle
    (row left zero). With ``snap=True``, outside points are assigned to the nearest triangle
    centroid and their barycentric coordinates are clipped/renormalised.
    """
    X = np.asarray(X, float)
    n = bz.n_local(d)
    loc = mesh.locate(X)
    inside = loc >= 0
    if snap and (~inside).any():
        cen = mesh.verts[mesh.tris].mean(1)
        from scipy.spatial import cKDTree

        _, nn = cKDTree(cen).query(X[~inside])
        loc = loc.copy()
        loc[~inside] = nn
    use = loc >= 0
    idx = np.where(use)[0]
    b = mesh.barycentric(loc[idx], X[idx])
    if snap:
        b = np.clip(b, 0, None)
        b = b / b.sum(1, keepdims=True)
    phi = bz.basis(b, d)  # (n_use, n)
    rows = np.repeat(idx, n)
    cols = (loc[idx][:, None] * n + np.arange(n)[None, :]).ravel()
    B = sp.csr_matrix((phi.ravel(), (rows, cols)), shape=(len(X), mesh.n_tris * n))
    return B, (use if snap else inside)


def disk_points(center: np.ndarray, radius: float, n_r: int = 3, n_theta: int = 8):
    """Equal-weight polar quadrature of a disk (radii at area-centroids of equal-area annuli)."""
    r = radius * np.sqrt((np.arange(n_r) + 0.5) / n_r)
    th = 2 * np.pi * (np.arange(n_theta) + 0.5) / n_theta
    R, T = np.meshgrid(r, th, indexing="ij")
    pts = np.stack([R.ravel() * np.cos(T.ravel()), R.ravel() * np.sin(T.ravel())], 1)
    w = np.full(len(pts), 1.0 / len(pts))
    return np.asarray(center)[None, :] + pts, w


def footprint_matrix(mesh: Mesh, d: int, point_sets):
    """Measurement-footprint operator ``(A_i f) = sum_q w_q f(y_q)`` (average over the support).

    ``point_sets`` is a list of ``(pts (k,2), weights (k,))``. Quadrature points falling outside the
    meshed domain (holes / outside tissue) are dropped and the remaining weights renormalised, i.e.
    the footprint is the average over its *intersection with the tissue domain*. Returns ``(B, frac)``
    where ``frac[i]`` is the retained weight fraction (0 = fully outside; row zero).
    """
    n = bz.n_local(d)
    sizes = np.array([len(p[0]) for p in point_sets])
    owner = np.repeat(np.arange(len(point_sets)), sizes)
    P = np.vstack([p[0] for p in point_sets])
    W = np.concatenate([np.asarray(p[1], float) for p in point_sets])
    loc = mesh.locate(P)
    ok = loc >= 0
    wsum = np.bincount(owner, weights=W, minlength=len(point_sets))
    kept = np.bincount(owner[ok], weights=W[ok], minlength=len(point_sets))
    frac = np.divide(kept, wsum, out=np.zeros_like(kept), where=wsum > 0)
    idx = np.where(ok)[0]
    b = mesh.barycentric(loc[idx], P[idx])
    phi = bz.basis(b, d)
    wn = W[idx] / np.where(kept[owner[idx]] > 0, kept[owner[idx]], 1.0)
    rows = np.repeat(owner[idx], n)
    cols = (loc[idx][:, None] * n + np.arange(n)[None, :]).ravel()
    vals = (phi * wn[:, None]).ravel()
    B = sp.csr_matrix((vals, (rows, cols)), shape=(len(point_sets), mesh.n_tris * n))
    return B, frac


def evaluate(B: sp.spmatrix, C: np.ndarray) -> np.ndarray:
    return B @ C
