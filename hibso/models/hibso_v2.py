"""HiBSO v2: Noise-Variance-Normalized Hierarchical Broken-Spline Operator.

MATH_SPEC
---------
State space:
    Broken degree-d Bernstein-Bezier space P_d(T)^M over a conforming, hole-preserving
    planar triangulation T of Omega subset R^2 (normalised so sqrt(|Omega|) = 1).
    Coefficients C in R^{(M * n_loc) x G} (float64), n_loc = (d+1)(d+2)/2.

Symmetries & invariants:
    - Rigid-motion invariance of scalar field predictions, gates (g0, g1), jump statistics
      (T0, T1), and edge descriptors z_e.
    - Vector equivariance of spatial gradients: grad f(Rx + t) = R grad f(x).
    - Hierarchy constraint: 0 <= g1_e <= g0_e <= 1 on every interior edge e.

Key mathematical fix over v1 (DASSO):
    In v1, the gate cost c_{r,e} = G * kappa_r * ell_e did NOT cancel the biharmonic
    interior-penalty scaling s_{0,e} = ell_e/h_e^3, s_{1,e} = ell_e/h_e, nor observation
    noise sigma^2 or triangle sampling density n_T. Consequently, under unit-variance noise,
    the expected gate-opening ratio scaled as q0/c0 ~ sigma^2 * M^{5/2} / N, severely
    over-opening edges on pure kinks and noisy single-cell/Visium transcriptomics.

    In HiBSO v2, we estimate training-only noise variance sigma_hat^2 (robust local
    first-difference MAD estimator, zero test leakage) and define the per-edge jump
    variance scale:
        v_{0,e} = sigma_hat^2 * (1/n_eff(T+) + 1/n_eff(T-)) * psi_0(d),
        v_{1,e} = sigma_hat^2 / h_e^2 * (1/n_eff(T+) + 1/n_eff(T-)) * psi_1(d),
    and set the gate cost to:
        c_{r,e} = tau_r * mu_r * s_{r,e} * G * v_{r,e}.
    Then the unconstrained minimiser is purely dimensionless:
        a_{r,e} = tau_r / (tau_r + T_{r,e}),    T_{r,e} = ||H_e^{(r)} C||_F^2 / (G * v_{r,e}),
    making the gate threshold invariant to mesh size h_e, noise variance sigma^2, channel
    count G, sampling density n_T, and penalty scale mu_r.

Optional multi-channel shared-interface pooling naturally aggregates evidence across all G
channels (sum_g ||H_e^{(r)} C_g||^2 / sigma_g^2), raising jump SNR by sqrt(G).

Complexity:
    Same sparse matrix pattern as v1: O(M * n_loc^2) assembly; sparse LU/CG per outer iter.
    Degree d=1 uses n_loc=3 (half the DOFs of d=2, reducing variance and factorization fill-in).
"""
from __future__ import annotations

import resource
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import scipy.sparse as sp

from ..geometry.triangulation import Mesh
from ..optimization.coefficient_solver import SPDFactor
from ..optimization.convergence import Diagnostics, History, check_monotone
from ..optimization.gate_solver import solve_gates
from ..splines.evaluation import point_matrix
from .dasso import DassoConfig, Operators
from .observation_models import GaussianObs


def estimate_noise_var_knn(X: np.ndarray, Y: np.ndarray, k: int = 1, seed: int = 0) -> np.ndarray:
    """Robust training-only noise variance estimator using nearest-neighbor first differences.

    Under Y(x) = f(x) + eps with smooth f and i.i.d. noise eps ~ (0, sigma^2), the difference
    of a point and its nearest neighbor cancels f(x) up to O(h), giving Var(Y_i - Y_nn) = 2 sigma^2.
    Using the MAD (median absolute deviation / 0.67448975) makes the estimate robust to true
    discontinuities (which affect only a small fraction of pairs near interfaces).
    """
    from scipy.spatial import cKDTree

    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    assert X.shape[0] == Y2.shape[0] and X.shape[0] >= 4, "Need >=4 training points for noise estimation"
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(Y2)), "Non-finite values in training data"
    tree = cKDTree(X)
    _, idx = tree.query(X, k=min(k + 1, len(X)))
    nn = idx[:, k]
    diff = Y2 - Y2[nn]
    # MAD estimate of sd(diff) = sqrt(2) * sigma -> sigma^2 = (mad / 0.67448975)^2 / 2
    mad = np.median(np.abs(diff - np.median(diff, axis=0, keepdims=True)), axis=0)
    sigma2 = (mad / 0.67448975) ** 2 / 2.0
    # Guard against strictly noiseless synthetic data
    fallback = np.maximum(np.var(diff, axis=0) / 2.0, 1e-8)
    sigma2 = np.where(sigma2 > 1e-10, sigma2, fallback)
    assert np.all(np.isfinite(sigma2)) and np.all(sigma2 > 0)
    return sigma2


def triangle_obs_counts(mesh: Mesh, X: np.ndarray, smooth_one_ring: bool = True) -> np.ndarray:
    """Count training observations per triangle (optionally floored by 1-ring mean for stability)."""
    loc = mesh.locate(np.asarray(X, dtype=np.float64))
    ok = loc >= 0
    cnt = np.bincount(loc[ok], minlength=mesh.n_tris).astype(np.float64)
    if smooth_one_ring:
        # Blend lightly with edge-adjacent triangles so an isolated empty triangle does not get n_eff=1
        adj_sum = cnt.copy()
        adj_wt = np.ones(mesh.n_tris, dtype=np.float64)
        tp = mesh.edge_tris[mesh.interior, 0]
        tm = mesh.edge_tris[mesh.interior, 1]
        np.add.at(adj_sum, tp, 0.25 * cnt[tm])
        np.add.at(adj_sum, tm, 0.25 * cnt[tp])
        np.add.at(adj_wt, tp, 0.25)
        np.add.at(adj_wt, tm, 0.25)
        cnt = np.maximum(adj_sum / adj_wt, 1.0)
    else:
        cnt = np.maximum(cnt, 1.0)
    return cnt


def compute_jump_variance_scale(
    mesh: Mesh,
    X_train: np.ndarray,
    sigma2: np.ndarray,
    degree: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (v0, v1, mean_sigma2) where v_r is the per-channel expected noise jump variance on edge e.

    Uses the standard linear-estimator variance proxy (1/n+ + 1/n-) * h_e^{-2r} * psi_r(d), where
    psi_r(d) accounts for polynomial-degree leverage: degree-1 has n_loc=3, degree-2 has n_loc=6.
    """
    n_eff = triangle_obs_counts(mesh, X_train, smooth_one_ring=True)
    ie = mesh.interior
    tp, tm = mesh.edge_tris[ie, 0], mesh.edge_tris[ie, 1]
    h = np.maximum(mesh.edge_height()[ie], 1e-12)
    inv_n = 1.0 / n_eff[tp] + 1.0 / n_eff[tm]
    n_loc = (degree + 1) * (degree + 2) // 2
    # Trace-variance amplification on triangle edges scales roughly with n_loc
    psi0 = float(n_loc) / 3.0
    psi1 = float(n_loc) * (1.0 + degree)
    s2_mean = float(np.mean(sigma2))
    v0 = np.maximum(s2_mean * inv_n * psi0, 1e-12)
    v1 = np.maximum(s2_mean * inv_n * psi1 / (h**2), 1e-12)
    assert np.all(np.isfinite(v0)) and np.all(np.isfinite(v1))
    return v0, v1, s2_mean


@dataclass
class HiBSOv2Config:
    degree: int = 2
    lam_bend: float = 1e-4
    mu0: float = 1.0
    mu1: float = 1.0
    tau0: float = 12.0   # dimensionless SNR^2 threshold for C^-1 value jump gate
    tau1: float = 12.0   # dimensionless SNR^2 threshold for C^0 derivative kink gate
    eta: float = 0.0
    ridge: float = 1e-6
    scaling: str = "biharmonic"
    gate_mode: str = "hier"  # hier | value | deriv | none
    solver: str = "direct"
    max_outer: int = 40
    tol: float = 1e-7
    gate_init: float = 0.0
    noise_weighted: bool = True  # pool channels weighted by 1/sigma_g^2
    h_grad_pen: float = 0.0      # optional P1-like H1 Dirichlet smoothing for d=1 (where E=0!)

    def to_dict(self):
        return asdict(self)


def _dirichlet_grad_matrix(mesh: Mesh, d: int) -> sp.csr_matrix:
    """Broken H1 Dirichlet energy matrix sum_T int_T ||grad f_T||^2 dA (essential when d=1 since E=0!)."""
    from ..splines import bernstein as bz

    n = bz.n_local(d)
    bary, w = bz.triangle_quadrature(max(d, 1))
    gB, _ = bz.basis_partials(bary, d)  # (q, n, 3)
    g = mesh.grad_bary  # (M, 3, 2)
    grad = np.einsum("qam,tmk->tqak", gB, g, optimize=True)
    K = np.einsum("q,tqak,tqbk->tab", w, grad, grad, optimize=True) * mesh.areas[:, None, None]
    K = 0.5 * (K + K.transpose(0, 2, 1))
    M = mesh.n_tris
    return sp.bsr_matrix((K, np.arange(M), np.arange(M + 1)), shape=(M * n, M * n)).tocsr()


@dataclass
class HiBSOv2Fit:
    C: np.ndarray
    g0: np.ndarray
    g1: np.ndarray
    T0: np.ndarray  # dimensionless value-jump SNR^2 statistic per interior edge
    T1: np.ndarray  # dimensionless normal-derivative-jump SNR^2 statistic per interior edge
    J0: np.ndarray  # raw mean-square value jump ||H0_e C||_F
    J1: np.ndarray  # raw mean-square derivative jump ||H1_e C||_F
    sigma2: np.ndarray
    v0: np.ndarray
    v1: np.ndarray
    cfg: HiBSOv2Config
    ops: Operators
    obs: GaussianObs
    history: History
    diag: Diagnostics
    final_matrix: sp.spmatrix | None = None
    prior_mean: np.ndarray = field(default_factory=lambda: np.zeros(1))

    def predict(self, X: np.ndarray, snap: bool = False):
        B, inside = point_matrix(self.ops.mesh, X, self.cfg.degree, snap=snap)
        out = np.where(inside[:, None], B @ self.C, np.nan)
        return out, inside


class HiBSOv2Model:
    """Noise-variance-normalized Hierarchical Broken-Spline Operator (HiBSO v2)."""

    def __init__(self, mesh: Mesh, cfg: HiBSOv2Config | None = None, ops: Operators | None = None):
        self.cfg = cfg or HiBSOv2Config()
        self.mesh = mesh
        dcfg = DassoConfig(
            degree=self.cfg.degree,
            lam_bend=self.cfg.lam_bend,
            mu0=self.cfg.mu0,
            mu1=self.cfg.mu1,
            eta=self.cfg.eta,
            ridge=self.cfg.ridge,
            scaling=self.cfg.scaling,
            gate_mode=self.cfg.gate_mode,
            solver=self.cfg.solver,
            max_outer=self.cfg.max_outer,
            tol=self.cfg.tol,
            gate_init=self.cfg.gate_init,
        )
        self.dcfg = dcfg
        self.ops = ops or Operators(mesh, dcfg)
        self._D_mat = _dirichlet_grad_matrix(mesh, self.cfg.degree) if self.cfg.h_grad_pen > 0 else None

    def _penalty_matrix(self, g0: np.ndarray, g1: np.ndarray) -> sp.csc_matrix:
        cfg, ops = self.cfg, self.ops
        A = cfg.lam_bend * ops.E + cfg.ridge * sp.identity(ops.ndof, format="csr")
        if self._D_mat is not None:
            A = A + cfg.h_grad_pen * self._D_mat
        if cfg.gate_mode in ("hier", "value", "deriv", "none"):
            d0 = np.repeat(cfg.mu0 * ops.s0 * g0**2, ops.J.nq)
            A = A + ops.J.H0.T @ sp.diags(d0) @ ops.J.H0
        if cfg.gate_mode in ("hier", "deriv", "none"):
            d1 = np.repeat(cfg.mu1 * ops.s1 * g1**2, ops.J.nq)
            A = A + ops.J.H1.T @ sp.diags(d1) @ ops.J.H1
        return A.tocsc()

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        B_train: sp.csr_matrix | None = None,
        sigma2: np.ndarray | None = None,
        tau0: np.ndarray | float | None = None,
        tau1: np.ndarray | float | None = None,
        snap: bool = True,
    ) -> HiBSOv2Fit:
        cfg, ops = self.cfg, self.ops
        t_start = time.perf_counter()
        X_train = np.asarray(X_train, dtype=np.float64)
        Y2 = np.asarray(Y_train, dtype=np.float64)
        if Y2.ndim == 1:
            Y2 = Y2[:, None]
        G = Y2.shape[1]
        if B_train is None:
            B_train, _ = point_matrix(self.mesh, X_train, cfg.degree, snap=snap)
        obs = GaussianObs(B_train, Y2)

        s2 = estimate_noise_var_knn(X_train, Y2) if sigma2 is None else np.broadcast_to(np.asarray(sigma2, float), (G,)).copy()
        v0, v1, s2_mean = compute_jump_variance_scale(self.mesh, X_train, s2, cfg.degree)
        # Channel noise-weighting factor for standardized jump test
        w_ch = (s2_mean / s2) if cfg.noise_weighted else np.ones(G, dtype=np.float64)

        E = ops.n_edges
        t0_arr = np.full(E, cfg.tau0 if tau0 is None else tau0, dtype=np.float64) if np.ndim(cfg.tau0 if tau0 is None else tau0) == 0 else np.asarray(tau0, dtype=np.float64)
        t1_arr = np.full(E, cfg.tau1 if tau1 is None else tau1, dtype=np.float64) if np.ndim(cfg.tau1 if tau1 is None else tau1) == 0 else np.asarray(tau1, dtype=np.float64)

        # Noise-variance-normalized gate costs (exact cancellation of s_{r,e}, mu_r, G, sigma^2, h_e^{-2r}!)
        c0 = t0_arr * cfg.mu0 * ops.s0 * G * v0
        c1 = t1_arr * cfg.mu1 * ops.s1 * G * v1
        big = 1e12
        c0 = np.where(ops.fixed, big, c0)
        c1 = np.where(ops.fixed, big, c1)

        c_bar = obs.prior_mean()
        g0 = np.ones(E) if cfg.gate_mode in ("none", "deriv") else np.full(E, cfg.gate_init, dtype=np.float64)
        g1 = np.ones(E) if cfg.gate_mode == "none" else np.full(E, cfg.gate_init, dtype=np.float64)
        C = np.tile(c_bar[None, :], (ops.ndof, 1))

        s = ops.mesh.areas.sum() / obs.N
        BtB = (obs.B.T @ obs.B).tocsc()
        BtY = obs.B.T @ obs.Y

        hist, diag = History(), Diagnostics()
        prev_obj = np.inf
        A_last = None
        S0 = S1 = np.zeros(E)

        for it in range(cfg.max_outer):
            A_pen = self._penalty_matrix(g0, g1)
            A = (s * BtB + A_pen).tocsc()
            rhs = s * BtY + cfg.ridge * c_bar[None, :]
            ts = time.perf_counter()
            fac = SPDFactor(A, cfg.solver)
            C, sinfo = fac.solve(rhs)
            hist.coef_seconds.append(time.perf_counter() - ts)
            hist.linear_residual.append(sinfo.rel_residual)
            A_last = A
            if not np.all(np.isfinite(C)):
                diag.fail("non-finite coefficients")
                break

            # Weighted squared jumps per edge
            r0 = ops.J.H0 @ C
            r1 = ops.J.H1 @ C
            S0 = ((r0**2).reshape(E, ops.J.nq, G) * w_ch[None, None, :]).sum((1, 2))
            S1 = ((r1**2).reshape(E, ops.J.nq, G) * w_ch[None, None, :]).sum((1, 2))
            q0 = cfg.mu0 * ops.s0 * S0
            q1 = cfg.mu1 * ops.s1 * S1

            tg = time.perf_counter()
            ng0, ng1, ginfo = solve_gates(q0, c0, q1, c1, cfg.eta, ops.L, cfg.gate_mode)
            hist.gate_seconds.append(time.perf_counter() - tg)
            hist.gate_kkt.append(ginfo.kkt_residual)
            hist.gate_violation.append(ginfo.max_violation)
            dg = float(max(np.abs(ng0 - g0).max(initial=0), np.abs(ng1 - g1).max(initial=0)))
            g0, g1 = ng0, ng1

            # Exact objective value
            data_val = s * float(np.sum((obs.Y - obs.B @ C) ** 2))
            bend_val = cfg.lam_bend * float(np.sum(C * (ops.E @ C)))
            d_val = cfg.h_grad_pen * float(np.sum(C * (self._D_mat @ C))) if self._D_mat is not None else 0.0
            ridge_val = cfg.ridge * float(np.sum((C - c_bar[None, :]) ** 2))
            j_val = float(np.sum(q0 * g0**2) + (np.sum(q1 * g1**2) if cfg.gate_mode in ("hier", "deriv", "none") else 0.0))
            gt_val = float(
                (np.sum(c0 * (1 - g0) ** 2) if cfg.gate_mode in ("hier", "value") else 0.0)
                + (np.sum(c1 * (1 - g1) ** 2) if cfg.gate_mode in ("hier", "deriv") else 0.0)
            )
            cn_val = cfg.eta * float(g0 @ (ops.L @ g0) + (g1 @ (ops.L @ g1) if cfg.gate_mode in ("hier", "deriv") else 0.0)) if cfg.eta > 0 else 0.0
            obj = data_val + bend_val + d_val + ridge_val + j_val + gt_val + cn_val
            hist.objective.append(obj)
            hist.data.append(data_val)
            hist.max_dgamma.append(dg)

            if abs(prev_obj - obj) <= cfg.tol * (1 + abs(obj)) and dg < 1e-5:
                diag.status = "converged"
                break
            prev_obj = obj
        else:
            diag.status = "max_iter"

        diag.n_outer = len(hist.objective)
        diag.monotone, diag.max_increase = check_monotone(hist.objective, 1e-8)
        diag.wall_seconds = time.perf_counter() - t_start
        diag.peak_memory_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        J0 = np.sqrt(np.maximum((ops.J.H0 @ C) ** 2, 0.0).reshape(E, ops.J.nq, G).sum((1, 2)))
        J1 = np.sqrt(np.maximum((ops.J.H1 @ C) ** 2, 0.0).reshape(E, ops.J.nq, G).sum((1, 2)))
        T0 = S0 / (G * v0)
        T1 = S1 / (G * v1)
        assert np.all(np.isfinite(J0)) and np.all(np.isfinite(T0))
        return HiBSOv2Fit(C, g0, g1, T0, T1, J0, J1, s2, v0, v1, cfg, ops, obs, hist, diag, A_last, c_bar)

