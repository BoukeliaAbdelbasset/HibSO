"""Primal-Dual Lagrange Multiplier (Rao Score) Test for Regional Interface Necessity (V8 Task 1.2).

MATH_SPEC
---------
Given the unconstrained converged HiBSO-L1 Hessian A and solution C_unc (A C_unc = rhs),
enforce regional continuity U_R C = 0 (compressed to full-rank orthonormal rows U_ind):

    S_R = U_ind A^{-1} U_ind^T,
    mu_R^* = S_R^{-1} (U_ind C_unc).

The generalized Rao score / Lagrange Multiplier statistic equals twice the exact quadratic
objective increase induced by forcing the region R to be continuous:

    T_LM(R) = tr(mu_R^{*T} S_R mu_R^*) = tr((U_ind C_unc)^T S_R^{-1} (U_ind C_unc)).

Effective-DoF-adjusted Stein's Unbiased Risk Estimate change (Delta-SURE):
    Delta_df(R) = s * tr((B V)^T (B V) S_R^{-1}),    where A V = U_ind^T,
    Delta_SURE(R) = ||Y - B C_R||_F^2 - ||Y - B C_unc||_F^2 - 2 * sigma^2 * Delta_df(R).

Both T_LM(R) and Delta_SURE(R) are calibrated against the exact same operator applied to the
B null surrogates using the cached S_R^{-1} factorization (zero extra sparse factorizations!).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from ..models.hibso_l1 import HiBSOL1Fit, HiBSOL1Model
from ..optimization.coefficient_solver import SPDFactor
from .hard_constraint_solver import _compress_constraints, _stack_region_H0


@dataclass
class RaoLMResult:
    """Rao score / Lagrange Multiplier test result for a candidate edge region R."""

    t_lm_obs: float
    delta_sure_obs: float
    delta_df: float
    delta_train_rss: float
    constraint_rank: int
    raw_rows: int
    schur_cond: float
    p_lm_vs_surr: float
    t_lm_surr_median: float
    t_lm_surr_q95: float
    t_lm_null_vec: np.ndarray
    quad_obj_diff_check: float  # |T_LM - 2*(Q(C_R) - Q(C_unc))| identity check


def compute_rao_lm_test(
    free_fit: HiBSOL1Fit,
    edge_indices: np.ndarray,
    C_surrogates: np.ndarray | None = None,
    sigma2_est: float | None = None,
    rank_tol: float = 1e-10,
) -> RaoLMResult:
    """Compute exact generalized Rao score T_LM(R) and Delta-SURE calibrated against surrogates.

    Parameters
    ----------
    free_fit : Converged unconstrained HiBSOL1Fit with `final_matrix` populated.
    edge_indices : 1D array of interior edge indices forming region R.
    C_surrogates : Optional (B, n_dof, G) surrogate coefficient array from CachedADMMBatchSolver.
    sigma2_est : Optional scalar noise variance estimate (defaults to mean(free_fit.sigma2)).
    """
    assert free_fit.final_matrix is not None, "free_fit.final_matrix required"
    ops = free_fit.ops
    obs = free_fit.obs
    nq = ops.J.nq
    H0 = ops.J.H0.tocsr()
    edge_idx = np.asarray(edge_indices, dtype=np.int64)
    if len(edge_idx) == 0:
        return RaoLMResult(0.0, 0.0, 0.0, 0.0, 0, 0, 1.0, 1.0, 0.0, 0.0, np.zeros(0), 0.0)

    U_R = _stack_region_H0(H0, edge_idx, nq)
    raw_rows = int(U_R.shape[0])
    U_ind, _, r, _, _ = _compress_constraints(U_R, rank_tol=rank_tol)
    if r == 0:
        return RaoLMResult(0.0, 0.0, 0.0, 0.0, 0, raw_rows, 1.0, 1.0, 0.0, 0.0, np.zeros(0), 0.0)

    # Data-independent base SPD Hessian A0 eliminates Hauck-Donner suppression
    # (step-softened adaptive IRLS weights shrink S_R^{-1} on true steps and break
    # exchangeability against surrogates).
    s_w = float(ops.mesh.areas.sum() / obs.N)
    BtB = (obs.B.T @ obs.B).tocsc()
    A0_csc = HiBSOL1Model(ops.mesh, free_fit.cfg, ops=ops)._base_matrix(BtB, s_w)
    fac0 = SPDFactor(A0_csc, free_fit.cfg.solver)
    Ut = U_ind.T.toarray()
    V = fac0.solve_fast(Ut) if hasattr(fac0, "solve_fast") else fac0.solve(Ut)[0]
    S = U_ind @ V
    S = 0.5 * (S + S.T)
    eigs = np.linalg.eigvalsh(S)
    cond_s = float(eigs[-1] / max(eigs[0], 1e-15)) if eigs[0] > 0.0 else float("inf")
    S_inv = la.solve(S, np.eye(r, dtype=np.float64), assume_a="pos") if eigs[0] > 1e-14 else la.pinvh(S)

    # Observed generalized Rao score T_LM(R) = tr((U C_unc)^T S0^{-1} (U C_unc))
    gap_obs = U_ind @ free_fit.C  # (r, G)
    mu_obs = S_inv @ gap_obs
    t_lm_obs = float(np.sum(gap_obs * mu_obs))

    # Exact quadratic identity verification on the base quadratic problem A0 C0 = rhs0
    rhs0 = s_w * (obs.B.T @ obs.Y) + free_fit.cfg.ridge * free_fit.prior_mean[None, :]
    C0_unc = fac0.solve_fast(rhs0) if hasattr(fac0, "solve_fast") else fac0.solve(rhs0)[0]
    gap0 = U_ind @ C0_unc
    mu0 = S_inv @ gap0
    t_lm_q0 = float(np.sum(gap0 * mu0))
    C0_R = C0_unc - V @ mu0
    q_unc = 0.5 * float(np.sum(C0_unc * (A0_csc @ C0_unc))) - float(np.sum(C0_unc * rhs0))
    q_con = 0.5 * float(np.sum(C0_R * (A0_csc @ C0_R))) - float(np.sum(C0_R * rhs0))
    id_err = abs(t_lm_q0 - 2.0 * (q_con - q_unc))

    # Effective-DoF-adjusted Delta-SURE using base Hessian A0 / S0^{-1}
    BV = obs.B @ V  # (N, r)
    delta_df = float(s_w * np.sum((BV @ S_inv) * BV))
    C_R = free_fit.C - V @ mu_obs
    rss_unc = float(np.sum((obs.Y - obs.B @ free_fit.C) ** 2))
    rss_con = float(np.sum((obs.Y - obs.B @ C_R) ** 2))
    delta_rss = rss_con - rss_unc
    sig2 = float(np.mean(free_fit.sigma2)) if sigma2_est is None else float(sigma2_est)
    G = free_fit.C.shape[1]
    delta_sure = delta_rss - 2.0 * sig2 * delta_df * G

    # Calibrate against B surrogates using the exact same fixed S0^{-1} operator
    if C_surrogates is not None and len(C_surrogates) > 0:
        B_n = C_surrogates.shape[0]
        t_null = np.empty(B_n, dtype=np.float64)
        for b in range(B_n):
            gb = U_ind @ C_surrogates[b]
            mb = S_inv @ gb
            t_null[b] = float(np.sum(gb * mb))
        p_lm = float((1 + np.sum(t_null >= t_lm_obs)) / (B_n + 1))
        med_n = float(np.median(t_null))
        q95_n = float(np.quantile(t_null, 0.95))
    else:
        t_null = np.zeros(0, dtype=np.float64)
        p_lm = float("nan")
        med_n = float("nan")
        q95_n = float("nan")

    return RaoLMResult(
        t_lm_obs=t_lm_obs,
        delta_sure_obs=delta_sure,
        delta_df=delta_df,
        delta_train_rss=delta_rss,
        constraint_rank=r,
        raw_rows=raw_rows,
        schur_cond=cond_s,
        p_lm_vs_surr=p_lm,
        t_lm_surr_median=med_n,
        t_lm_surr_q95=q95_n,
        t_lm_null_vec=t_null,
        quad_obj_diff_check=float(id_err),
    )

