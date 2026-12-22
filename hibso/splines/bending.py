"""Bending (thin-plate) energy matrix E: c^T E c = sum_T int_T ||Hess f_T||_F^2 dA."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import bernstein as bz
from ..geometry.triangulation import Mesh


def local_bending_blocks(mesh: Mesh, d: int) -> np.ndarray:
    """Per-triangle (M, n, n) blocks, integrated exactly (quadrature exact to degree 2(d-2))."""
    n = bz.n_local(d)
    if d < 2:
        return np.zeros((mesh.n_tris, n, n))
    bary, w = bz.triangle_quadrature(max(d, 2))
    _, hB = bz.basis_partials(bary, d)  # (q, n, 3, 3)
    g = mesh.grad_bary  # (M, 3, 2)
    # Hess_cart[t,q,a,k,l] = sum_{m,n} hB[q,a,m,n] g[t,m,k] g[t,n,l]
    H = np.einsum("qamn,tmk,tnl->tqakl", hB, g, g, optimize=True)
    K = np.einsum("q,tqakl,tqbkl->tab", w, H, H, optimize=True)
    K = K * mesh.areas[:, None, None]
    return 0.5 * (K + K.transpose(0, 2, 1))  # exact symmetry (removes round-off asymmetry)


def bending_matrix(mesh: Mesh, d: int) -> sp.csr_matrix:
    K = local_bending_blocks(mesh, d)
    n = K.shape[1]
    return _bsr(K, n)


def _bsr(K, n):
    M = K.shape[0]
    indptr = np.arange(M + 1)
    indices = np.arange(M)
    return sp.bsr_matrix((K, indices, indptr), shape=(M * n, M * n)).tocsr()
