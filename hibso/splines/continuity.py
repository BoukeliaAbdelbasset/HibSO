"""Value-jump (H0) and normal-derivative-jump (H1) operators on interior edges.

For an interior edge ``e`` with incident triangles ``(T+, T-)`` and unit normal ``n_e`` (out of T+),
with Gauss-Legendre nodes ``s_k`` and weights ``w_k`` (sum 1) on ``[0, 1]`` along the edge:

* row ``(e,k)`` of ``H0`` is ``sqrt(w_k) (phi_{T+}(x_k) - phi_{T-}(x_k))``,
* row ``(e,k)`` of ``H1`` is ``sqrt(w_k) n_e . (grad phi_{T+}(x_k) - grad phi_{T-}(x_k))``.

Hence ``||H0_e c||^2 = (1/l_e) int_e [f]^2 ds`` is the *mean-square value jump* and
``||H1_e c||^2 = (1/l_e) int_e [d_n f]^2 ds`` the mean-square normal-derivative jump. The number of
nodes ``d+1`` integrates the squared jump (degree 2d on the edge) exactly.

Continuity classes (precise): ``H0 c = 0`` <=> f is C^0 across e (f is continuous along e).
If additionally ``H1 c = 0`` then f is C^1 across e (because the tangential derivative jump
vanishes whenever the trace jump vanishes). ``H0 c != 0`` is a C^{-1} (value-discontinuity) interface.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from . import bernstein as bz
from ..geometry.triangulation import Mesh


@dataclass
class JumpOperators:
    H0: sp.csr_matrix
    H1: sp.csr_matrix
    nq: int
    n_edges: int  # number of interior edges
    edge_ids: np.ndarray  # mesh edge index of each interior edge (== mesh.interior)

    def edge_sums(self, rows_sq: np.ndarray) -> np.ndarray:
        """Sum squared row values per interior edge. ``rows_sq`` shape (E*nq,) or (E*nq, G)."""
        r = rows_sq.reshape(self.n_edges, self.nq, *rows_sq.shape[1:])
        return r.sum(1)


def build_jump_operators(mesh: Mesh, d: int) -> JumpOperators:
    n = bz.n_local(d)
    E = mesh.interior
    nq = d + 1
    s, w = bz.gauss_legendre_01(nq)
    p = mesh.verts[mesh.edge_pq[E, 0]]
    q = mesh.verts[mesh.edge_pq[E, 1]]
    X = p[:, None, :] + s[None, :, None] * (q - p)[:, None, :]  # (E, nq, 2)
    tp, tm = mesh.edge_tris[E, 0], mesh.edge_tris[E, 1]
    nrm = mesh.normals[E]  # (E, 2)
    ne = len(E)
    sw = np.sqrt(w)[None, :, None]

    def side(t):
        flat_t = np.repeat(t, nq)
        b = mesh.barycentric(flat_t, X.reshape(-1, 2))
        phi = bz.basis(b, d).reshape(ne, nq, n)
        gB, _ = bz.basis_partials(b, d)
        g = mesh.grad_bary[flat_t]
        grad = np.einsum("kam,kmc->kac", gB, g).reshape(ne, nq, n, 2)
        dn = np.einsum("eqac,ec->eqa", grad, nrm)
        return phi, dn

    phip, dnp = side(tp)
    phim, dnm = side(tm)
    rows = np.repeat(np.arange(ne * nq), n)
    colp = (np.repeat(tp, nq)[:, None] * n + np.arange(n)[None, :]).ravel()
    colm = (np.repeat(tm, nq)[:, None] * n + np.arange(n)[None, :]).ravel()
    shape = (ne * nq, mesh.n_tris * n)

    def assemble(vp, vm):
        r = np.concatenate([rows, rows])
        c = np.concatenate([colp, colm])
        v = np.concatenate([(vp * sw).ravel(), (-vm * sw).ravel()])
        return sp.csr_matrix((v, (r, c)), shape=shape)

    return JumpOperators(assemble(phip, phim), assemble(dnp, dnm), nq, ne, E)
