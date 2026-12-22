"""Bernstein-Bezier basis on a triangle.

Conventions
-----------
* Barycentric coordinates ``b = (b1, b2, b3)`` with ``b1 + b2 + b3 = 1``.
* Multi-indices ``(i, j, k)`` with ``i + j + k = d`` are ordered by
  :func:`multi_indices` (lexicographic in ``i`` descending, then ``j`` descending).
  The *local coefficient index* ``a`` is the position in that list.
* ``B_ijk^d(b) = d!/(i! j! k!) b1^i b2^j b3^k``.

Derivatives are taken with respect to the three barycentric variables, treating
``F(b1, b2, b3) = sum c_ijk B_ijk(b)`` as a homogeneous-form polynomial defined on
all of R^3. Because ``f(x) = F(b(x))`` with ``b`` affine in ``x``, the chain rule
``grad f = sum_m dF/db_m grad b_m`` and
``Hess f = sum_{m,n} d2F/db_m db_n grad b_m grad b_n^T`` is exact.
"""
from __future__ import annotations

from math import factorial

import numpy as np


def multi_indices(d: int) -> np.ndarray:
    """All (i, j, k), i+j+k = d, shape (n_loc, 3), n_loc = (d+1)(d+2)/2."""
    if d < 0:
        raise ValueError("degree must be >= 0")
    out = []
    for i in range(d, -1, -1):
        for j in range(d - i, -1, -1):
            out.append((i, j, d - i - j))
    return np.asarray(out, dtype=np.int64)


def n_local(d: int) -> int:
    return (d + 1) * (d + 2) // 2


def _multinomial(d: int, idx: np.ndarray) -> np.ndarray:
    return np.array(
        [factorial(d) / (factorial(i) * factorial(j) * factorial(k)) for i, j, k in idx],
        dtype=float,
    )


def _powers(b: np.ndarray, e: np.ndarray):
    """Return P0=b^e, P1=e b^(e-1), P2=e(e-1) b^(e-2), each shape (..., n, 3)."""
    bb = b[..., None, :]  # (..., 1, 3)
    ee = e[None, :, :] if b.ndim == 1 else e
    ee = np.broadcast_to(e, bb.shape[:-2] + e.shape).astype(float)
    p0 = np.where(ee == 0, 1.0, bb**ee)
    e1 = np.maximum(ee - 1, 0)
    p1 = np.where(ee >= 1, ee * bb**e1, 0.0)
    e2 = np.maximum(ee - 2, 0)
    p2 = np.where(ee >= 2, ee * (ee - 1) * bb**e2, 0.0)
    return p0, p1, p2


def basis(b: np.ndarray, d: int) -> np.ndarray:
    """Basis values, shape (..., n_loc). ``b`` has shape (..., 3)."""
    b = np.asarray(b, dtype=float)
    idx = multi_indices(d)
    coef = _multinomial(d, idx)
    p0, _, _ = _powers(b, idx)
    return coef * np.prod(p0, axis=-1)


def basis_partials(b: np.ndarray, d: int):
    """First and second partial derivatives w.r.t. barycentric variables.

    Returns ``(grad, hess)`` with shapes ``(..., n_loc, 3)`` and ``(..., n_loc, 3, 3)``.
    """
    b = np.asarray(b, dtype=float)
    idx = multi_indices(d)
    coef = _multinomial(d, idx)
    p0, p1, p2 = _powers(b, idx)
    n = idx.shape[0]
    grad = np.zeros(b.shape[:-1] + (n, 3))
    hess = np.zeros(b.shape[:-1] + (n, 3, 3))
    for m in range(3):
        others = [o for o in range(3) if o != m]
        grad[..., m] = coef * p1[..., m] * p0[..., others[0]] * p0[..., others[1]]
        hess[..., m, m] = coef * p2[..., m] * p0[..., others[0]] * p0[..., others[1]]
    for m in range(3):
        for nn in range(m + 1, 3):
            o = 3 - m - nn
            val = coef * p1[..., m] * p1[..., nn] * p0[..., o]
            hess[..., m, nn] = val
            hess[..., nn, m] = val
    return grad, hess


def domain_points(d: int) -> np.ndarray:
    """Bezier domain points (barycentric coordinates ``(i,j,k)/d``) of each coefficient."""
    return multi_indices(d) / float(d) if d > 0 else np.array([[1 / 3, 1 / 3, 1 / 3]])


def gauss_legendre_01(n: int):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def triangle_quadrature(n: int):
    """Collapsed (Duffy) Gauss rule on the reference triangle in barycentric coordinates.

    Exact for polynomials of total degree <= 2n-1. Weights sum to 1 (i.e. relative to area).
    Returns (bary (n*n, 3), weights (n*n,)).
    """
    # Gauss-Jacobi would be optimal; Gauss-Legendre with the Duffy Jacobian (1-u) is
    # exact for degree <= 2n-2 which is sufficient for the uses below (we pick n generously).
    u, wu = gauss_legendre_01(n)
    v, wv = gauss_legendre_01(n)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    w = (wu[:, None] * wv[None, :]) * (1 - uu) * 2.0  # area of ref triangle is 1/2 -> normalise to 1
    b1 = uu
    b2 = (1 - uu) * vv
    b3 = 1 - b1 - b2
    bary = np.stack([b1.ravel(), b2.ravel(), b3.ravel()], axis=-1)
    return bary, w.ravel()
