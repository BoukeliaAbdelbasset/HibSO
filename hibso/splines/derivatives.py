"""Gradient / Hessian evaluation operators for piecewise Bezier fields."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import bernstein as bz
from ..geometry.triangulation import Mesh


def gradient_matrices(mesh: Mesh, X: np.ndarray, d: int, tri_idx: np.ndarray | None = None):
    """Sparse ``(Gx, Gy)`` with ``(Gx c)_i = d f/dx (x_i)`` evaluated *in triangle* ``tri_idx[i]``.

    If ``tri_idx`` is None the containing triangle is located (points outside -> zero rows).
    Passing explicit ``tri_idx`` allows one-sided gradients on an interface.
    """
    X = np.asarray(X, float)
    n = bz.n_local(d)
    loc = mesh.locate(X) if tri_idx is None else np.asarray(tri_idx)
    use = np.where(loc >= 0)[0]
    b = mesh.barycentric(loc[use], X[use])
    gB, _ = bz.basis_partials(b, d)  # (k, n, 3)
    g = mesh.grad_bary[loc[use]]  # (k, 3, 2)
    grad = np.einsum("kam,kmc->kac", gB, g)  # (k, n, 2)
    rows = np.repeat(use, n)
    cols = (loc[use][:, None] * n + np.arange(n)[None, :]).ravel()
    shape = (len(X), mesh.n_tris * n)
    Gx = sp.csr_matrix((grad[..., 0].ravel(), (rows, cols)), shape=shape)
    Gy = sp.csr_matrix((grad[..., 1].ravel(), (rows, cols)), shape=shape)
    return Gx, Gy


def evaluate_gradient(mesh: Mesh, C: np.ndarray, X: np.ndarray, d: int, tri_idx=None) -> np.ndarray:
    """Gradient of the field at X, shape (N, 2, G) for coefficient matrix C (ndof, G)."""
    Gx, Gy = gradient_matrices(mesh, X, d, tri_idx)
    C = C.reshape(C.shape[0], -1)
    return np.stack([Gx @ C, Gy @ C], axis=1)
