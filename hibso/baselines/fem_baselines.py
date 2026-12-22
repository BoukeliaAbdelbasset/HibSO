"""Finite-element spatial smoothing and free-discontinuity baselines on the conforming P1 mesh.

All three methods use P1 Lagrange finite elements on the hole-preserving triangulation with natural
(homogeneous Neumann) boundary conditions, so there is no smoothing across tissue cavities.

Methods
-------
* ``fem_sr_pde``: Independent Python re-implementation of Spatial Regression with PDE penalization
  (Sangalli, Ramsay & Ramsay 2013, JRSS B, doi:10.1111/rssb.12009):
      min_f  ||Y - Psi f||_F^2 + lam * tr(f^T K M^{-1} K f),
  using the lumped mass matrix M and stiffness matrix K. (The official R ``fdaPDE`` package is not
  installed in this Python environment.)
* ``ambrosio_tortorelli``: Phase-field relaxation of the Mumford-Shah functional
  (Ambrosio & Tortorelli 1990, CPAM, doi:10.1002/cpa.3160430805):
      min_{f, v}  s ||Y - Psi f||_F^2 + alpha * sum_T v_T^2 |grad f_T|^2 |T|
                  + beta * int (eps |grad v|^2 + (1-v)^2 / (4 eps)) dA,
  solved by alternating sparse SPD linear solves for f and v in [0, 1].
* ``tv_lagged``: Total-variation (ROF-style) regularized reconstruction via lagged diffusivity / IRLS:
      min_f  s ||Y - Psi f||_F^2 + alpha * sum_T sqrt(|grad f_T|^2 + eps^2) |T|.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import SpatialBaseline, register


def _ensure_2d_y(Y: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, float)
    return Y[:, None] if Y.ndim == 1 else Y


def _p1_eval_matrix(mesh, X: np.ndarray, snap: bool = True) -> sp.csr_matrix:
    X = np.asarray(X, float)
    loc = mesh.locate(X)
    if snap and (loc < 0).any():
        from scipy.spatial import cKDTree

        cen = mesh.verts[mesh.tris].mean(1)
        _, nn = cKDTree(cen).query(X[loc < 0])
        loc = loc.copy()
        loc[loc < 0] = nn
    use = np.where(loc >= 0)[0]
    b = mesh.barycentric(loc[use], X[use])
    if snap:
        b = np.clip(b, 0.0, None)
        b /= np.maximum(b.sum(axis=1, keepdims=True), 1e-15)
    rows = np.repeat(use, 3)
    cols = mesh.tris[loc[use]].ravel()
    return sp.csr_matrix((b.ravel(), (rows, cols)), shape=(len(X), mesh.n_verts))


def _p1_stiffness_and_lumped_mass(mesh, tri_weights: np.ndarray | None = None):
    """Assemble weighted P1 stiffness matrix K(w) and lumped mass vector m."""
    tris = mesh.tris
    M = mesh.n_tris
    nv = mesh.n_verts
    g = mesh.grad_bary  # (M, 3, 2)
    A = mesh.areas
    w = A if tri_weights is None else (A * tri_weights)
    # Local stiffness: K_ij = w_t * (grad_i . grad_j)
    Kl = np.einsum("t,tik,tjk->tij", w, g, g)
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    K = sp.coo_matrix((Kl.ravel(), (rows, cols)), shape=(nv, nv)).tocsc()
    m = np.zeros(nv, float)
    for j in range(3):
        np.add.at(m, tris[:, j], A / 3.0)
    return K, np.maximum(m, 1e-15)


def _p1_tri_grad_sq(mesh, f: np.ndarray) -> np.ndarray:
    """Compute per-triangle ||grad f_T||_F^2 summed over channels for vertex values f (nv, G)."""
    fv = f[mesh.tris]  # (M, 3, G)
    grad = np.einsum("tmg,tmk->tkg", fv, mesh.grad_bary)  # (M, 2, G)
    return np.sum(grad**2, axis=(1, 2))


@register("fem_sr_pde")
class FEMSRPDEBaseline(SpatialBaseline):
    """SR-PDE spatial regression with isotropic Laplacian penalty on the tissue mesh."""

    default_grid = {"lam": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        if mesh is None:
            raise ValueError("fem_sr_pde requires a mesh")
        Y2 = _ensure_2d_y(Y)
        Psi = _p1_eval_matrix(mesh, X)
        K, m = _p1_stiffness_and_lumped_mass(mesh)
        lam = float(self.hyper.get("lam", 1e-4))
        s = float(mesh.areas.sum()) / max(len(X), 1)
        P = (K @ sp.diags(1.0 / m) @ K).tocsc()
        A = (s * (Psi.T @ Psi) + lam * P + 1e-9 * sp.identity(mesh.n_verts, format="csc")).tocsc()
        rhs = s * (Psi.T @ Y2)
        self.f_ = spla.spsolve(A, rhs)
        if self.f_.ndim == 1:
            self.f_ = self.f_[:, None]
        self.mesh_ = mesh
        return self

    def predict(self, Xq):
        return _p1_eval_matrix(self.mesh_, Xq) @ self.f_


@register("ambrosio_tortorelli")
class AmbrosioTortorelliBaseline(SpatialBaseline):
    """Ambrosio-Tortorelli phase-field Mumford-Shah approximation on the P1 tissue mesh."""

    default_grid = {"alpha": [1e-3, 1e-2, 1e-1], "beta": [1e-3, 1e-2]}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        if mesh is None:
            raise ValueError("ambrosio_tortorelli requires a mesh")
        Y2 = _ensure_2d_y(Y)
        G = Y2.shape[1]
        Psi = _p1_eval_matrix(mesh, X)
        s = float(mesh.areas.sum()) / max(len(X), 1)
        PtP = (Psi.T @ Psi).tocsc()
        PtY = Psi.T @ Y2
        K_unit, m = _p1_stiffness_and_lumped_mass(mesh)
        h_med = float(np.median(np.sqrt(mesh.areas)))
        alpha = float(self.hyper.get("alpha", 1e-2))
        beta = float(self.hyper.get("beta", 1e-2))
        eps = float(self.hyper.get("eps", 1.5 * h_med))
        eta_at = float(self.hyper.get("eta_at", 1e-3))
        n_iter = int(self.hyper.get("n_iter", 15))
        if budget and "n_iter" in budget:
            n_iter = int(budget["n_iter"])

        v = np.ones(mesh.n_verts, float)
        I_n = sp.identity(mesh.n_verts, format="csc")
        f = np.zeros((mesh.n_verts, G), float)
        # Precompute v-step static matrix
        M_lump = sp.diags(m, format="csc")
        Av_base = (beta * eps * K_unit + (beta / (4.0 * eps)) * M_lump + 1e-12 * I_n).tocsc()
        rhs_v = (beta / (4.0 * eps)) * m

        for _ in range(n_iter):
            # f-step with edge-phase weight v^2 + eta_at averaged per triangle
            v_tri = np.mean(v[mesh.tris], axis=1)
            Kf, _ = _p1_stiffness_and_lumped_mass(mesh, tri_weights=v_tri**2 + eta_at)
            Af = (s * PtP + alpha * Kf + 1e-9 * I_n).tocsc()
            f = spla.spsolve(Af, s * PtY)
            if f.ndim == 1:
                f = f[:, None]
            # v-step
            gsq_tri = _p1_tri_grad_sq(mesh, f)
            g_vert = np.zeros(mesh.n_verts, float)
            for j in range(3):
                np.add.at(g_vert, mesh.tris[:, j], (mesh.areas / 3.0) * gsq_tri)
            Av = (Av_base + sp.diags(alpha * g_vert, format="csc")).tocsc()
            v_new = np.clip(spla.spsolve(Av, rhs_v), 0.0, 1.0)
            if np.max(np.abs(v_new - v)) < 1e-4:
                v = v_new
                break
            v = v_new
        self.f_ = f
        self.v_ = v
        self.mesh_ = mesh
        return self

    def predict(self, Xq):
        return _p1_eval_matrix(self.mesh_, Xq) @ self.f_


@register("tv_lagged")
class TVLaggedBaseline(SpatialBaseline):
    """Total-variation regularized P1 FEM via lagged diffusivity / IRLS."""

    default_grid = {"alpha": [1e-4, 1e-3, 1e-2, 1e-1]}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        if mesh is None:
            raise ValueError("tv_lagged requires a mesh")
        Y2 = _ensure_2d_y(Y)
        Psi = _p1_eval_matrix(mesh, X)
        s = float(mesh.areas.sum()) / max(len(X), 1)
        PtP = (Psi.T @ Psi).tocsc()
        PtY = Psi.T @ Y2
        I_n = sp.identity(mesh.n_verts, format="csc")
        alpha = float(self.hyper.get("alpha", 1e-2))
        eps = float(self.hyper.get("eps", 1e-2))
        n_iter = int(self.hyper.get("n_iter", 20))
        if budget and "n_iter" in budget:
            n_iter = int(budget["n_iter"])

        w_tri = np.ones(mesh.n_tris, float)
        f = np.zeros((mesh.n_verts, Y2.shape[1]), float)
        for _ in range(n_iter):
            K, _ = _p1_stiffness_and_lumped_mass(mesh, tri_weights=w_tri)
            A = (s * PtP + alpha * K + 1e-9 * I_n).tocsc()
            f_new = spla.spsolve(A, s * PtY)
            if f_new.ndim == 1:
                f_new = f_new[:, None]
            gsq = _p1_tri_grad_sq(mesh, f_new)
            w_tri = 0.5 / np.sqrt(gsq + eps**2)
            if np.max(np.abs(f_new - f)) < 1e-5:
                f = f_new
                break
            f = f_new
        self.f_ = f
        self.mesh_ = mesh
        return self

    def predict(self, Xq):
        return _p1_eval_matrix(self.mesh_, Xq) @ self.f_

