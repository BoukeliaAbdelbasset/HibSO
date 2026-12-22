"""Bezier patch utilities: de Casteljau reference evaluator, interpolation of functions, degree elevation."""
from __future__ import annotations

import numpy as np

from . import bernstein as bz
from ..geometry.triangulation import Mesh


def de_casteljau(coeffs: np.ndarray, d: int, b: np.ndarray) -> np.ndarray:
    """Evaluate one patch with coefficients ``coeffs`` (n_loc,) at barycentric points ``b`` (n,3).

    Independent reference implementation (not using the closed-form Bernstein basis) used to
    cross-validate :func:`hibso.splines.bernstein.basis`.
    """
    idx = bz.multi_indices(d)
    out = np.zeros(len(b))
    for p, bp in enumerate(b):
        level = {tuple(t): c for t, c in zip(idx, coeffs)}
        for r in range(d, 0, -1):
            nxt = {}
            for i in range(r):
                for j in range(r - i):
                    k = r - 1 - i - j
                    nxt[(i, j, k)] = bp[0] * level[(i + 1, j, k)] + bp[1] * level[(i, j + 1, k)] + bp[2] * level[(i, j, k + 1)]
            level = nxt
        out[p] = level[(0, 0, 0)]
    return out


def domain_point_coords(mesh: Mesh, d: int) -> np.ndarray:
    """Cartesian positions of all Bezier domain points, shape (M, n_loc, 2)."""
    dp = bz.domain_points(d)  # (n,3) barycentric
    v = mesh.verts[mesh.tris]  # (M,3,2)
    return np.einsum("an,mnk->mak", dp, v)


def interpolate(mesh: Mesh, d: int, fn) -> np.ndarray:
    """Coefficients (M*n_loc,) of the broken degree-d interpolant of ``fn`` at the domain points.

    (Exact for any polynomial of degree <= d.) Solves a small Vandermonde-like system per triangle
    (same for all triangles in barycentric coordinates).
    """
    dp = bz.domain_points(d)
    V = bz.basis(dp, d)  # (n, n): f(domain point a) = sum_b V[a,b] c_b
    X = domain_point_coords(mesh, d).reshape(-1, 2)
    vals = np.asarray(fn(X)).reshape(mesh.n_tris, -1)
    c = np.linalg.solve(V, vals.T).T
    return c.reshape(-1)


def degree_elevate_matrix(d: int) -> np.ndarray:
    """Matrix mapping degree-d Bezier coefficients to degree-(d+1) coefficients of the same polynomial."""
    idx_d, idx_e = bz.multi_indices(d), bz.multi_indices(d + 1)
    pos = {tuple(t): a for a, t in enumerate(idx_d)}
    T = np.zeros((len(idx_e), len(idx_d)))
    for a, (i, j, k) in enumerate(idx_e):
        for m, (di, dj, dk) in enumerate([(1, 0, 0), (0, 1, 0), (0, 0, 1)]):
            src = (i - di, j - dj, k - dk)
            if min(src) >= 0:
                T[a, pos[src]] += (i, j, k)[m] / (d + 1)
    return T
