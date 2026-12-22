"""Single-Factorization Cached-Cholesky/LU ADMM Solver for HiBSO-L1 (V8 Task 1.1).

MATH_SPEC
---------
Minimizes the exact half-scaled Charbonnier-regularized broken Bernstein-Bezier objective:

    min_{C, Z_0, Z_1}  0.5 tr(C^T A_0 C) - tr(C^T rhs)
                     + sum_{r in {0,1}} sum_{e=1}^E a_tilde_{r,e} sqrt(||Z_{r,e}||_F^2 / g_norm + delta_r^2)
    s.t.  Z_r = H^{(r)} C,   r in {0, 1},

where:
    A_0 = s B^T B + lam_grad D + lam_bend E + eps I,
    rhs = s B^T Y + eps 1 c_bar^T,
    a_tilde_{r,e} = 0.5 * alpha_{r,e} * ell_e.

Single constant SPD factorization per mesh (reused across ALL ADMM iterations AND ALL B surrogates):
    M_const = A_0 + rho * sum_{r active} H^{(r)T} H^{(r)} = L L^T   (CHOLMOD if available, else
    symmetric SuperLU with MMD_ATA ordering — backend reported explicitly via `backend` flag).

Vectorized O(B * E * G) proximal Z-update:
    By rotational symmetry, Z_{r,e} = (u / v) V_{r,e}, v = ||V_{r,e}||_F, where u in [0, v] solves
        g(u) = u - v + beta * u / sqrt(u^2 / g_norm + delta_r^2) = 0,
        beta = a_tilde_{r,e} / (rho * g_norm).
    Since g'(u) = 1 + beta * delta_r^2 / (u^2/g_norm + delta_r^2)^{3/2} >= 1, 4 safeguarded Newton
    steps converge globally to < 1e-12. When delta_r <= 1e-12, uses exact group soft-thresholding.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ..geometry.triangulation import Mesh
from ..optimization.coefficient_solver import SPDFactor
from ..splines.evaluation import point_matrix
from .hibso_l1 import HiBSOL1Config, HiBSOL1Fit, HiBSOL1Model
from .hibso_v2 import estimate_noise_var_knn
from .observation_models import GaussianObs


@dataclass
class ADMMTiming:
    """Detailed timing breakdown and backend disclosure for cached ADMM batch solves."""

    backend: str
    cholmod_available: bool
    n_surrogates: int
    n_admm_iters: int
    rho: float
    factor_s: float
    obs_polish_s: float
    batch_admm_s: float
    total_s: float


def _prox_charbonnier_group(
    V: np.ndarray,
    beta: np.ndarray,
    delta: float,
    g_norm: float,
    n_newton: int = 4,
) -> np.ndarray:
    """Exact vectorized group proximal operator for Charbonnier penalty.

    Parameters
    ----------
    V : (nq, E, K, G) array where K=1 (observed) or K=B (surrogates).
    beta : (E,) array of a_tilde_{r,e} / (rho * g_norm).
    delta : scalar smoothing parameter delta_r >= 0.
    g_norm : G (shared_channels=True) or 1.0.
    """
    v = np.sqrt(np.maximum(np.sum(V * V, axis=(0, 3)), 0.0))  # (E, K)
    b_col = beta[:, None]
    if delta <= 1e-12:
        thr = b_col * np.sqrt(g_norm)
        scale = np.where(v > 1e-15, np.maximum(0.0, 1.0 - thr / np.maximum(v, 1e-15)), 0.0)
        return V * scale[None, :, :, None]

    d2 = float(delta * delta)
    inv_g = 1.0 / g_norm
    # Safeguarded Newton on u in [0, v] initialized at closed-form small-u linearization
    u = v / (1.0 + b_col / max(delta, 1e-12))
    lo = np.zeros_like(v)
    hi = v.copy()
    for _ in range(n_newton):
        q = u * u * inv_g + d2
        sq = np.sqrt(q)
        g_val = u - v + b_col * u / sq
        g_der = 1.0 + b_col * d2 / (q * sq)
        lo = np.where(g_val < 0.0, u, lo)
        hi = np.where(g_val > 0.0, u, hi)
        u_new = u - g_val / g_der
        u = np.where((u_new >= lo) & (u_new <= hi), u_new, 0.5 * (lo + hi))
    scale = np.where(v > 1e-15, u / np.maximum(v, 1e-15), 0.0)
    return V * scale[None, :, :, None]


def _default_rho(a_tilde_max: float, delta: float, s: float, g_norm: float) -> float:
    """Scale-invariant ADMM penalty matched to per-channel Charbonnier curvature."""
    if a_tilde_max <= 0.0:
        return 1e-4
    curv = a_tilde_max / (max(delta, 1e-3) * max(g_norm, 1.0))
    return float(np.clip(0.06 * curv, 1e-5, 0.5))


class CachedADMMBatchSolver:
    """Reuses ONE sparse SPD factorization across all ADMM iterations and all B surrogates."""

    def __init__(
        self,
        mesh: Mesh,
        X_train: np.ndarray,
        cfg: HiBSOL1Config,
        alpha0_edge: np.ndarray,
        alpha1_edge: np.ndarray,
        B_train: sp.csr_matrix | None = None,
        BtB: sp.csc_matrix | None = None,
        ops=None,
        rho: float | None = None,
        n_iters: int = 35,
        tol: float = 1e-4,
    ):
        self.mesh = mesh
        self.cfg = cfg
        self.n_iters = int(n_iters)
        self.tol = float(tol)

        base_mod = HiBSOL1Model(mesh, cfg, ops=ops)
        self.ops = base_mod.ops
        self._D_mat = base_mod._D_mat
        if B_train is None:
            B_train, _ = point_matrix(mesh, np.asarray(X_train, dtype=np.float64), cfg.degree, snap=True)
        self.B_train = B_train.tocsr()
        self.BtB = (self.B_train.T @ self.B_train).tocsc() if BtB is None else BtB.tocsc()
        self.N = int(self.B_train.shape[0])
        self.s = float(self.ops.mesh.areas.sum() / self.N)
        self.A0 = base_mod._base_matrix(self.BtB, self.s)

        self.ne = int(self.ops.n_edges)
        self.nq = int(self.ops.J.nq)
        self.ndof = int(self.ops.ndof)
        self.ell = np.asarray(self.ops.ell, dtype=np.float64)
        self.H0 = self.ops.J.H0.tocsr()
        self.H1 = self.ops.J.H1.tocsr()
        self.a0 = np.maximum(np.asarray(alpha0_edge, dtype=np.float64), 0.0)
        self.a1 = np.maximum(np.asarray(alpha1_edge, dtype=np.float64), 0.0)
        self.use_h0 = bool(np.any(self.a0 > 0.0))
        self.use_h1 = bool(np.any(self.a1 > 0.0))

        self.a0_tilde = 0.5 * self.a0 * self.ell
        self.a1_tilde = 0.5 * self.a1 * self.ell

        # Choose rho scaled to active Charbonnier curvature (also accounting for base matrix scale)
        a_max = max(
            float(np.median(self.a0_tilde[self.a0_tilde > 0])) if self.use_h0 else 0.0,
            float(np.median(self.a1_tilde[self.a1_tilde > 0])) if self.use_h1 else 0.0,
        )
        d_ref = cfg.delta0 if self.use_h0 else cfg.delta1
        g_norm_rho = float(getattr(cfg, "_g_norm_hint", 1.0))
        self.rho = _default_rho(a_max, d_ref, self.s, g_norm_rho) if rho is None else float(rho)

        # Single constant SPD factorization per mesh!
        M = self.A0.tocsr()
        if self.use_h0:
            M = M + self.rho * (self.H0.T @ self.H0)
        if self.use_h1:
            M = M + self.rho * (self.H1.T @ self.H1)
        M = M.tocsc()
        t_f = time.perf_counter()
        self.factor = SPDFactor(M, "direct")
        self.factor_s = float(time.perf_counter() - t_f)
        self.cholmod_available = bool(self.factor.backend == "cholmod")
        self.backend = (
            "cholmod-cached-admm"
            if self.cholmod_available
            else "superlu-symmetric-mmd-ata-fallback-cached-admm"
        )
        self._H0T = self.H0.T.tocsr() if self.use_h0 else None
        self._H1T = self.H1.T.tocsr() if self.use_h1 else None

    def solve_batch(
        self,
        Y_batch: np.ndarray,
        return_C: bool = False,
        min_iters: int = 8,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        """Solve ADMM simultaneously for K fields of shape (K, N, G).

        Returns `(J0_batch, J1_batch, C_batch_or_None, n_iters_run)`.
        """
        Yb = np.asarray(Y_batch, dtype=np.float64)
        if Yb.ndim == 2:
            Yb = Yb[None, :, :]
        K, N, G = Yb.shape
        assert N == self.N
        g_norm = float(G) if self.cfg.shared_channels else 1.0
        beta0 = self.a0_tilde / (self.rho * g_norm)
        beta1 = self.a1_tilde / (self.rho * g_norm)

        # Reshape (K, N, G) -> (N, K*G) for BLAS-3 sparse matmul & single triangular backsolve
        Y_mat = np.transpose(Yb, (1, 0, 2)).reshape(N, K * G)
        BtY = self.B_train.T @ Y_mat
        c_bar = np.mean(Y_mat, axis=0, keepdims=True)  # (1, K*G)
        rhs_base = np.asfortranarray(self.s * BtY + self.cfg.ridge * c_bar, dtype=np.float64)

        n0 = self.H0.shape[0]
        n1 = self.H1.shape[0]
        Z0 = np.zeros((n0, K * G), dtype=np.float64) if self.use_h0 else None
        U0 = np.zeros((n0, K * G), dtype=np.float64) if self.use_h0 else None
        Z1 = np.zeros((n1, K * G), dtype=np.float64) if self.use_h1 else None
        U1 = np.zeros((n1, K * G), dtype=np.float64) if self.use_h1 else None

        C = np.zeros((self.ndof, K * G), dtype=np.float64)
        iters_done = 0
        has_fast = hasattr(self.factor, "solve_fast")
        for it in range(self.n_iters):
            rhs = rhs_base
            if self.use_h0 and Z0 is not None and U0 is not None and self._H0T is not None:
                rhs = rhs + self.rho * (self._H0T @ (Z0 - U0))
            if self.use_h1 and Z1 is not None and U1 is not None and self._H1T is not None:
                rhs = rhs + self.rho * (self._H1T @ (Z1 - U1))

            if has_fast:
                C = self.factor.solve_fast(rhs)
            else:
                C, _ = self.factor.solve(rhs)
            check_conv = ((it + 1) >= min_iters) and (((it + 1) % 5 == 0) or (it + 1 == self.n_iters))
            max_rel = 0.0

            if self.use_h0 and Z0 is not None and U0 is not None:
                HC0 = self.H0 @ C
                V0 = HC0 + U0
                V0_4 = V0.reshape(self.ne, self.nq, K, G).transpose(1, 0, 2, 3)
                Z0_new = _prox_charbonnier_group(V0_4, beta0, self.cfg.delta0, g_norm).transpose(1, 0, 2, 3).reshape(n0, K * G)
                r0 = HC0 - Z0_new
                if check_conv:
                    s0 = self.rho * (Z0_new - Z0)
                    rel0 = max(
                        float(np.linalg.norm(r0)) / max(float(np.linalg.norm(HC0)), 1e-12),
                        float(np.linalg.norm(s0)) / max(float(np.linalg.norm(self.rho * U0)), 1e-12),
                    )
                    max_rel = max(max_rel, rel0)
                Z0 = Z0_new
                U0 = U0 + r0

            if self.use_h1 and Z1 is not None and U1 is not None:
                HC1 = self.H1 @ C
                V1 = HC1 + U1
                V1_4 = V1.reshape(self.ne, self.nq, K, G).transpose(1, 0, 2, 3)
                Z1_new = _prox_charbonnier_group(V1_4, beta1, self.cfg.delta1, g_norm).transpose(1, 0, 2, 3).reshape(n1, K * G)
                r1 = HC1 - Z1_new
                if check_conv:
                    s1 = self.rho * (Z1_new - Z1)
                    rel1 = max(
                        float(np.linalg.norm(r1)) / max(float(np.linalg.norm(HC1)), 1e-12),
                        float(np.linalg.norm(s1)) / max(float(np.linalg.norm(self.rho * U1)), 1e-12),
                    )
                    max_rel = max(max_rel, rel1)
                Z1 = Z1_new
                U1 = U1 + r1

            iters_done = it + 1
            if check_conv and max_rel <= self.tol:
                break

        HC0_f = (self.H0 @ C).reshape(self.ne, self.nq, K, G)
        J0_b = np.sqrt(np.maximum(np.sum(HC0_f * HC0_f, axis=(1, 3)) / g_norm, 0.0)).T  # (K, E)
        if self.use_h1:
            HC1_f = (self.H1 @ C).reshape(self.ne, self.nq, K, G)
            J1_b = np.sqrt(np.maximum(np.sum(HC1_f * HC1_f, axis=(1, 3)) / g_norm, 0.0)).T
        else:
            J1_b = np.zeros((K, self.ne), dtype=np.float64)
        C_out = C.reshape(self.ndof, K, G).transpose(1, 0, 2) if return_C else None
        return J0_b, J1_b, C_out, iters_done


def fit_hibso_admm_batch(
    mesh: Mesh,
    X_train: np.ndarray,
    Y_obs: np.ndarray,
    Y_surrogates: np.ndarray,
    cfg: HiBSOL1Config,
    B_train: sp.csr_matrix | None = None,
    BtB: sp.csc_matrix | None = None,
    polish_iters: int = 3,
    admm_iters: int = 35,
    admm_tol: float = 1e-4,
    rho: float | None = None,
    chunk_size: int = 128,
    return_surr_C: bool = False,
) -> tuple[HiBSOL1Fit, np.ndarray, np.ndarray, np.ndarray | None, ADMMTiming]:
    """Fit observed field (with IRLS polishing) + B surrogates via single-factorization ADMM.

    Freezes observed `(alpha0_eff, alpha1_eff)` with `noise_scale=False` on all surrogate fits,
    preventing any double-scaling bug.
    """
    t0 = time.perf_counter()
    X = np.asarray(X_train, dtype=np.float64)
    Y2 = np.asarray(Y_obs, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    Ys = np.asarray(Y_surrogates, dtype=np.float64)
    if Ys.ndim == 2:
        Ys = Ys[:, :, None]
    B, N, G = Ys.shape

    if B_train is None:
        B_train, _ = point_matrix(mesh, X, cfg.degree, snap=True)
    BtB_mat = (B_train.T @ B_train).tocsc() if BtB is None else BtB.tocsc()

    # Exact V7 observed fit (with optional short polish_iters to match primal precision)
    t_pol = time.perf_counter()
    cfg_obs = HiBSOL1Config(**cfg.to_dict())
    if polish_iters > 0:
        cfg_obs.max_iter = max(cfg.max_iter, polish_iters)
    fit_obs = HiBSOL1Model(mesh, cfg_obs).fit(X, Y2, B_train=B_train, BtB=BtB_mat)
    obs_polish_s = float(time.perf_counter() - t_pol)

    # Single-factorization ADMM batch solver using FROZEN observed alpha0_eff/alpha1_eff
    cfg_s = HiBSOL1Config(**cfg.to_dict())
    cfg_s.noise_scale = False
    g_norm_hint = float(G) if cfg.shared_channels else 1.0
    setattr(cfg_s, "_g_norm_hint", g_norm_hint)
    solver = CachedADMMBatchSolver(
        mesh, X, cfg_s, fit_obs.alpha0_eff, fit_obs.alpha1_eff,
        B_train=B_train, BtB=BtB_mat, ops=fit_obs.ops,
        rho=rho, n_iters=admm_iters, tol=admm_tol,
    )

    t_b = time.perf_counter()
    J0_null = np.empty((B, solver.ne), dtype=np.float64)
    J1_null = np.empty((B, solver.ne), dtype=np.float64)
    C_null = np.empty((B, solver.ndof, G), dtype=np.float64) if return_surr_C else None
    max_it = 0
    for s0 in range(0, B, max(1, int(chunk_size))):
        s1 = min(B, s0 + max(1, int(chunk_size)))
        j0c, j1c, cc, ni = solver.solve_batch(Ys[s0:s1], return_C=return_surr_C)
        J0_null[s0:s1] = j0c
        J1_null[s0:s1] = j1c
        if return_surr_C and C_null is not None and cc is not None:
            C_null[s0:s1] = cc
        max_it = max(max_it, ni)
    batch_s = float(time.perf_counter() - t_b)

    timing = ADMMTiming(
        backend=solver.backend,
        cholmod_available=solver.cholmod_available,
        n_surrogates=B,
        n_admm_iters=max_it,
        rho=solver.rho,
        factor_s=solver.factor_s,
        obs_polish_s=obs_polish_s,
        batch_admm_s=batch_s,
        total_s=float(time.perf_counter() - t0),
    )
    return fit_obs, J0_null, J1_null, C_null, timing
