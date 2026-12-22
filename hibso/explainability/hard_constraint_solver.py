"""Exact equality-constrained KKT solver and constrained Charbonnier IRLS (HiBSO v5).

MATH_SPEC
---------
Solves the strictly convex quadratic subproblem with hard regional continuity constraints:

    min_C  0.5 tr(C^T A C) - tr(C^T b)    subject to   U_R C = 0,

where U_R in R^{m n_q x n_dof} stacks H_e^(0) for all interior edges e in region R.

Rank deficiency handling:
    Adjacent edges forming closed cycles or small patches can create linearly dependent
    rows in U_R. We apply rank-revealing SVD compression on the dense active constraint block
    (U_R has small row count r << n_dof): U_ind = V_r^T (orthonormalized rows spanning
    row(U_R) with singular values > rank_tol * s_max), preserving the exact constraint
    subspace {C : U_R C = 0} == {C : U_ind C = 0} while eliminating singular KKT blocks!

Schur-complement KKT solve:
    [ A       U_ind^T ] [ C_R   ] = [ b ]
    [ U_ind   0       ] [ lam_R ]   [ 0 ]

    1. Solve A C_free = b              (reusing single sparse SuperLU factorization)
    2. Solve A V      = U_ind^T        (V in R^{n_dof x r})
    3. Form  S        = U_ind V        (S in R^{r x r}, strictly SPD)
    4. Solve S lam_R  = U_ind C_free
    5. Recover C_R    = C_free - V lam_R

Diagnostics returned:
    - primal_feasibility: max |U_R C_R| (exact equality check, typically ~1e-14!)
    - kkt_stationarity:   ||A C_R + U_ind^T lam_R - b||_inf / max(||b||_inf, 1e-12)
    - constraint_rank / raw_rows: number of independent vs total constraint rows
    - schur_cond:         2-norm condition number of Schur complement S
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from ..models.hibso_l1 import HiBSOL1Config, HiBSOL1Fit, HiBSOL1Model
from ..optimization.coefficient_solver import SPDFactor


@dataclass
class KKTSolution:
    """Exact equality-constrained KKT solution with full optimality diagnostics."""

    C: np.ndarray
    lam: np.ndarray
    primal_feasibility: float
    kkt_stationarity: float
    raw_rows: int
    constraint_rank: int
    schur_cond: float
    n_outer_iters: int = 1
    converged: bool = True
    monotone_ok: bool = True
    max_obj_increase: float = 0.0
    rel_obj_change: float = 0.0
    min_kept_sv_ratio: float = 1.0
    max_dropped_sv_ratio: float = 0.0
    wall_s: float = 0.0
    schur_solver: str = "superlu_schur"


def _stack_region_H0(H0: sp.csr_matrix, edge_indices: np.ndarray, nq: int) -> sp.csr_matrix:
    rows = []
    for e in np.asarray(edge_indices, dtype=np.int64):
        e_i = int(e)
        rows.append(np.arange(e_i * nq, (e_i + 1) * nq, dtype=np.int64))
    ridx = np.concatenate(rows)
    return H0[ridx, :].tocsr()


def _compress_constraints(
    U_R: sp.csr_matrix, rank_tol: float = 1e-10
) -> tuple[sp.csr_matrix, np.ndarray, int, float, float]:
    """Rank-revealing SVD row compression on active columns of U_R.

    Returns `(U_ind, nnz_cols, rank, min_kept_sv_ratio, max_dropped_sv_ratio)`.
    """
    U_csc = U_R.tocsc()
    nnz_cols = np.where(np.diff(U_csc.indptr) > 0)[0]
    U_act = U_R[:, nnz_cols].toarray()
    _, s, vt = np.linalg.svd(U_act, full_matrices=False)
    if len(s) == 0 or s[0] <= 1e-15:
        return sp.csr_matrix((0, U_R.shape[1]), dtype=np.float64), nnz_cols, 0, 1.0, 0.0
    keep = s > (rank_tol * s[0])
    r = int(np.sum(keep))
    min_kept = float(s[r - 1] / s[0]) if r > 0 else 1.0
    max_drop = float(s[r] / s[0]) if r < len(s) else 0.0
    Q_act = vt[keep, :]  # (r, n_act), orthonormal rows
    rr = np.repeat(np.arange(r, dtype=np.int64), len(nnz_cols))
    cc = np.tile(nnz_cols.astype(np.int64), r)
    U_ind = sp.csr_matrix((Q_act.ravel(), (rr, cc)), shape=(r, U_R.shape[1]))
    U_ind.eliminate_zeros()
    return U_ind, nnz_cols, r, min_kept, max_drop


def _solve_schur_rhs(
    S: np.ndarray, rhs: np.ndarray, schur_solver: str, lu_piv: tuple | None = None
) -> tuple[np.ndarray, tuple | None]:
    if schur_solver == "ldl_schur":
        if lu_piv is None:
            lu_piv = la.ldl(S, lower=True, hermitian=True)
        L_f, D_f, perm = lu_piv
        # Solve P L D L^T P^T x = rhs -> permute rows cleanly
        inv_p = np.argsort(perm)
        rhs_p = rhs[perm]
        y1 = la.solve_triangular(L_f[perm], rhs_p, lower=True)
        y2 = la.solve(D_f, y1)
        x_p = la.solve_triangular(L_f[perm].T, y2, lower=False)
        return x_p[inv_p], lu_piv
    if lu_piv is None:
        lu_piv = la.lu_factor(S)
    return la.lu_solve(lu_piv, rhs), lu_piv


def solve_kkt_equality(
    A: sp.csc_matrix,
    b: np.ndarray,
    U_R: sp.csr_matrix,
    fac: SPDFactor | None = None,
    C_free: np.ndarray | None = None,
    solver: str = "direct",
    rank_tol: float = 1e-10,
    schur_solver: str = "superlu_schur",
) -> KKTSolution:
    """Solve min 0.5 tr(C^T A C) - tr(C^T b) s.t. U_R C = 0 via exact Schur-complement KKT.

    Supported `schur_solver` modes:
      - `"superlu_schur"`: sparse SuperLU factor for `A` + dense LU Schur solve for `S`.
      - `"schur_iter_refine"`: adds 1 step of iterative refinement on the 2x2 KKT residual.
      - `"ldl_schur"`: symmetric indefinite `scipy.linalg.ldl` on `S` + 1 iterative refinement step.
    """
    if schur_solver not in {"superlu_schur", "schur_iter_refine", "ldl_schur"}:
        raise ValueError(f"Unknown schur_solver: {schur_solver}")

    t0 = time.perf_counter()
    A_csc = A.tocsc()
    if fac is None:
        fac = SPDFactor(A_csc, solver)
    if C_free is None:
        C_free, _ = fac.solve(b)

    raw_rows = int(U_R.shape[0])
    if raw_rows == 0:
        res_st = float(np.max(np.abs(A_csc @ C_free - b)) / max(float(np.max(np.abs(b))), 1e-12))
        return KKTSolution(
            C_free.copy(), np.zeros((0, b.shape[1])), 0.0, res_st, 0, 0, 1.0,
            wall_s=float(time.perf_counter() - t0), schur_solver=schur_solver,
        )

    U_ind, _, r, min_kept, max_drop = _compress_constraints(U_R, rank_tol=rank_tol)
    if r == 0:
        res_st = float(np.max(np.abs(A_csc @ C_free - b)) / max(float(np.max(np.abs(b))), 1e-12))
        return KKTSolution(
            C_free.copy(), np.zeros((0, b.shape[1])), 0.0, res_st, raw_rows, 0, 1.0,
            min_kept_sv_ratio=min_kept, max_dropped_sv_ratio=max_drop,
            wall_s=float(time.perf_counter() - t0), schur_solver=schur_solver,
        )

    Ut = U_ind.T.toarray()            # (ndof, r)
    V, _ = fac.solve(Ut)              # (ndof, r)
    S = U_ind @ V                     # (r, r)
    S = 0.5 * (S + S.T)               # eliminate tiny FP asymmetry
    rhs_s = U_ind @ C_free            # (r, G)
    evals_s = np.linalg.eigvalsh(S)
    cond_s = float(evals_s[-1] / max(evals_s[0], 1e-15)) if evals_s[0] > 0 else float("inf")

    lam, s_fac = _solve_schur_rhs(S, rhs_s, schur_solver, lu_piv=None)
    C_R = C_free - V @ lam

    if schur_solver in {"schur_iter_refine", "ldl_schur"}:
        # One full 2x2 KKT iterative refinement step:
        #   r1 = b - A C_R - U^T lam,  r2 = -U C_R
        #   S dlam = U A^{-1} r1 - r2,  dC = A^{-1} r1 - V dlam
        r1 = b - A_csc @ C_R - U_ind.T @ lam
        r2 = -(U_ind @ C_R)
        z1, _ = fac.solve(r1)
        rhs_ref = U_ind @ z1 - r2
        dlam, _ = _solve_schur_rhs(S, rhs_ref, schur_solver, lu_piv=s_fac)
        dC = z1 - V @ dlam
        C_R = C_R + dC
        lam = lam + dlam

    primal = float(np.max(np.abs(U_R @ C_R)))
    stat_vec = A_csc @ C_R + U_ind.T @ lam - b
    stationarity = float(np.max(np.abs(stat_vec)) / max(float(np.max(np.abs(b))), 1e-12))
    return KKTSolution(
        C=C_R,
        lam=lam,
        primal_feasibility=primal,
        kkt_stationarity=stationarity,
        raw_rows=raw_rows,
        constraint_rank=r,
        schur_cond=cond_s,
        min_kept_sv_ratio=min_kept,
        max_dropped_sv_ratio=max_drop,
        wall_s=float(time.perf_counter() - t0),
        schur_solver=schur_solver,
    )


def fit_constrained_hibso_l1(
    free_fit: HiBSOL1Fit,
    edge_indices: np.ndarray,
    mode: str = "irls",
    max_iter: int = 8,
    tol: float = 1e-6,
    schur_solver: str = "superlu_schur",
) -> KKTSolution:
    """Solve exact hard-constrained HiBSO-L1 s.t. H_e^(0) C = 0 for all e in edge_indices.

    - `mode="fixed_hessian"`: single exact KKT solve at free_fit's converged IRLS Hessian A.
    - `mode="irls"`: exact constrained Charbonnier IRLS where EVERY quadratic subproblem
      strictly satisfies U_R C^{(k)} = 0.
    """
    assert free_fit.final_matrix is not None
    t_all = time.perf_counter()
    ops = free_fit.ops
    cfg = free_fit.cfg
    obs = free_fit.obs
    nq = ops.J.nq
    H0 = ops.J.H0.tocsr()
    H1 = ops.J.H1.tocsr()
    U_R = _stack_region_H0(H0, edge_indices, nq)

    A_free = free_fit.final_matrix.tocsc()
    b_free = A_free @ free_fit.C
    if mode == "fixed_hessian":
        return solve_kkt_equality(A_free, b_free, U_R, C_free=free_fit.C, solver=cfg.solver, schur_solver=schur_solver)

    # Full constrained Charbonnier IRLS
    ne, G = ops.n_edges, free_fit.C.shape[1]
    g_norm = float(G) if cfg.shared_channels else 1.0
    s = ops.mesh.areas.sum() / obs.N
    BtB = (obs.B.T @ obs.B).tocsc()
    BtY = obs.B.T @ obs.Y
    c_bar = free_fit.prior_mean
    mod = HiBSOL1Model(ops.mesh, cfg, ops=ops)
    A0 = mod._base_matrix(BtB, s)
    rhs = s * BtY + cfg.ridge * c_bar[None, :]

    w0 = free_fit.w0.copy()
    w1 = free_fit.w1.copy()
    a0 = free_fit.alpha0_eff
    a1 = free_fit.alpha1_eff
    ell = ops.ell

    # Enforce hard constraint strictly by zeroing soft penalty on constrained edges (redundant when U_R C=0)
    mask_c = np.zeros(ne, dtype=bool)
    mask_c[np.asarray(edge_indices, dtype=np.int64)] = True
    prev_obj = np.inf
    obj_trace: list[float] = []
    sol: KKTSolution | None = None
    converged = False
    rel_chg = float("inf")

    for it in range(max_iter):
        A = A0
        if np.any(a0 > 0):
            d0 = np.repeat(np.where(mask_c, 0.0, (a0 * ell * w0) / g_norm), nq)
            A = A + H0.T @ sp.diags(d0) @ H0
        if np.any(a1 > 0):
            d1 = np.repeat((a1 * ell * w1) / g_norm, nq)
            A = A + H1.T @ sp.diags(d1) @ H1
        A = A.tocsc()
        sol = solve_kkt_equality(A, rhs, U_R, solver=cfg.solver, schur_solver=schur_solver)
        C = sol.C
        J0 = np.sqrt(np.maximum(((H0 @ C) ** 2).reshape(ne, nq, G).sum((1, 2)) / g_norm, 0.0))
        J1 = np.sqrt(np.maximum(((H1 @ C) ** 2).reshape(ne, nq, G).sum((1, 2)) / g_norm, 0.0))
        data_val = s * float(np.sum((obs.Y - obs.B @ C) ** 2))
        bend_val = cfg.lam_bend * float(np.sum(C * (ops.E @ C)))
        d_val = cfg.lam_grad * float(np.sum(C * (mod._D_mat @ C))) if mod._D_mat is not None else 0.0
        ridge_val = cfg.ridge * float(np.sum((C - c_bar[None, :]) ** 2))
        j0_val = float(np.sum(np.where(mask_c, 0.0, a0 * ell * np.sqrt(J0**2 + cfg.delta0**2))))
        j1_val = float(np.sum(a1 * ell * np.sqrt(J1**2 + cfg.delta1**2)))
        obj = data_val + bend_val + d_val + ridge_val + j0_val + j1_val
        obj_trace.append(obj)
        w0 = 1.0 / (2.0 * np.sqrt(J0**2 + cfg.delta0**2))
        w1 = 1.0 / (2.0 * np.sqrt(J1**2 + cfg.delta1**2))
        if np.isfinite(prev_obj):
            rel_chg = abs(prev_obj - obj) / (1.0 + abs(obj))
            if rel_chg <= tol:
                converged = True
                break
        prev_obj = obj

    assert sol is not None
    max_inc = 0.0
    mono_ok = True
    for t in range(len(obj_trace) - 1):
        inc = obj_trace[t + 1] - obj_trace[t]
        if inc > max_inc:
            max_inc = float(inc)
        if inc > 1e-10 * (1.0 + abs(obj_trace[t])):
            mono_ok = False
    sol.n_outer_iters = len(obj_trace)
    sol.converged = converged
    sol.monotone_ok = mono_ok
    sol.max_obj_increase = float(max_inc)
    sol.rel_obj_change = float(rel_chg if np.isfinite(rel_chg) else 0.0)
    sol.wall_s = float(time.perf_counter() - t_all)
    return sol

