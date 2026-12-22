"""V7 Calibration-Aware Interface Inference, Refit-Aware Parametric Bootstrap & Applicability Diagnostics.

Implements three strict methodological guarantees:
  1. Prespecified null applicability diagnostics (`ACCEPTABLE`, `QUESTIONABLE`, `OUTSIDE_DOMAIN`).
  2. Cached operator (`B_train`, `BtB`) refit-aware parametric bootstrap propagating nuisance-parameter
     estimation uncertainty across bootstrap replicates with finite-simulation p-value correction:
         p_MC = (1 + sum_{b=1}^B 1[M_b >= M_obs]) / (B + 1)   (never returns zero).
  3. Three strictly separated output records (`statistical_evidence`, `descriptive_evidence`,
     `stability_evidence`) — never fusing p-values, jump magnitudes, and subsampling frequencies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import kurtosis

from ..geometry.triangulation import Mesh
from ..models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from ..null_models.anisotropic_gp import AnisoGPNullModel, fit_aniso_gp_null, generate_aniso_gp_surrogate
from ..splines.evaluation import point_matrix
from .cluster_inference import run_cluster_permutation_inference, standardize_obs_and_loo


@dataclass
class CalibrationAwareInterfaceResult:
    """Strictly separated three-axis HiBSO V7 output object."""

    statistical_evidence: dict
    descriptive_evidence: dict
    stability_evidence: dict | None = None


def compute_applicability_diagnostics(
    X: np.ndarray,
    Y: np.ndarray,
    null_model: AnisoGPNullModel,
) -> dict:
    """Assess whether observed field falls inside HiBSO's empirically validated calibration domain."""
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    res_pool = np.asarray(null_model.nug_pool, dtype=np.float64)
    ex_kurt = float(np.mean(kurtosis(res_pool, axis=0, fisher=True))) if len(res_pool) >= 10 else 0.0
    env = null_model.env_diag
    p90_p10 = float(env.get("p90_p10", 1.0))
    sig_obs = float(null_model.sigma_knn_obs)
    aspect = float(null_model.aspect)
    nug = float(null_model.nugget_frac)

    flags: list[str] = []
    if nug < 0.02 and sig_obs < 0.12:
        flags.append("extreme_snr_step_risk")
    if ex_kurt > 6.0:
        flags.append("heavy_tailed_residuals")
    if aspect > 6.0:
        flags.append("extreme_anisotropy")
    if p90_p10 > 5.0:
        flags.append("strong_heteroscedasticity")

    if "extreme_snr_step_risk" in flags or ex_kurt > 12.0:
        status = "OUTSIDE_DOMAIN"
    elif flags:
        status = "QUESTIONABLE"
    else:
        status = "ACCEPTABLE"

    return {
        "status": status,
        "flags": flags,
        "aspect": aspect,
        "nugget_frac": nug,
        "sigma_knn_obs": sig_obs,
        "excess_kurtosis": ex_kurt,
        "p90_p10": p90_p10,
        "lin_r2": float(env.get("lin_r2", 0.0)),
        "nug_var_frac": float(env.get("nug_var_frac", 0.0)),
    }


def run_refit_parametric_bootstrap(
    mesh: Mesh,
    X: np.ndarray,
    Y: np.ndarray,
    cfg: HiBSOL1Config,
    B: int = 199,
    seed: int = 0,
    tau_z: float = 2.0,
    stat_type: str = "excess_sum",
    refit_null: bool = True,
    plotting_pos: str = "hazen",
    n_rff: int = 200,
    studentize_by_refit: bool = True,
) -> CalibrationAwareInterfaceResult:
    """Run fixed-nuisance or refit-aware parametric bootstrap with cached B_train/BtB operators."""
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]

    # Cache spline evaluation & Gram matrices ONCE across all B+1 fits
    B_train, _ = point_matrix(mesh, X, cfg.degree, snap=True)
    BtB = (B_train.T @ B_train).tocsc()
    model = HiBSOL1Model(mesh, cfg)

    fit_obs = model.fit(X, Y2, B_train=B_train, BtB=BtB)
    J_obs = fit_obs.J0.copy()
    null_obs = fit_aniso_gp_null(X, Y2, seed=seed)
    app_diag = compute_applicability_diagnostics(X, Y2, null_obs)

    # Freeze regularization operator identically between observed & surrogate fits:
    # disable noise_scale on surrogate model so alpha0_eff/alpha1_eff are never double-scaled!
    cfg_surr = HiBSOL1Config(**cfg.to_dict())
    cfg_surr.noise_scale = False
    model_surr = HiBSOL1Model(mesh, cfg_surr, ops=fit_obs.ops)

    # Generate B parametric-bootstrap null replicates; optionally refit nuisance scale per replicate
    ne = len(J_obs)
    J_null = np.empty((B, ne), dtype=np.float64)
    refit_scales = np.ones(B, dtype=np.float64)
    refit_aspects = np.empty(B, dtype=np.float64)
    for b in range(B):
        Ys = generate_aniso_gp_surrogate(null_obs, X, seed=seed + 1000 + b, n_rff=n_rff)
        if refit_null:
            ns_b = fit_aniso_gp_null(X, Ys, seed=seed + 2000 + b)
            refit_aspects[b] = ns_b.aspect
            if studentize_by_refit:
                refit_scales[b] = max(ns_b.sigma_knn_obs, 1e-6)
        fit_b = model_surr.fit(
            X, Ys, B_train=B_train, BtB=BtB,
            alpha0_edge=fit_obs.alpha0_eff, alpha1_edge=fit_obs.alpha1_eff,
        )
        J_null[b] = fit_b.J0

    if refit_null and studentize_by_refit:
        obs_scale = max(null_obs.sigma_knn_obs, 1e-6)
        S_obs = J_obs / obs_scale
        S_null = J_null / refit_scales[:, None]
    else:
        S_obs, S_null = J_obs, J_null

    z_obs, z_null = standardize_obs_and_loo(
        S_obs, S_null, mode="normal_scores", seed=seed + 7777, plotting_pos=plotting_pos,
    )
    cl_df, edge_cid, null_max = run_cluster_permutation_inference(
        mesh, S_obs, S_null, tau_z=tau_z, stat_type=stat_type,
        Z_obs=z_obs, Z_loo=z_null, plotting_pos=plotting_pos,
    )
    # Global max-edge MC p-value (never returns 0)
    z_max_obs = float(np.max(z_obs))
    z_max_null = np.max(z_null, axis=1)
    p_edge_max = float((1 + np.sum(z_max_null >= z_max_obs)) / (B + 1))

    # Global max-cluster MC p-value (never returns 0)
    m_obs = float(cl_df["stat_obs"].max()) if not cl_df.empty else 0.0
    p_cluster_global = float((1 + np.sum(null_max >= m_obs)) / (B + 1)) if m_obs > 0.0 else 1.0

    stat_ev = {
        "z_obs": z_obs,
        "z_max_obs": z_max_obs,
        "p_edge_max_fwer": p_edge_max,
        "p_cluster_global_fwer": p_cluster_global,
        "cluster_table": cl_df,
        "edge_cluster_id": edge_cid,
        "null_max_stats": null_max,
        "stat_type": stat_type,
        "plotting_pos": plotting_pos,
        "refit_null": refit_null,
        "B": B,
        "tau_z": tau_z,
        "applicability": app_diag,
    }
    if refit_null:
        stat_ev["refit_aspect_med"] = float(np.median(refit_aspects))
        stat_ev["refit_aspect_iqr"] = float(np.subtract(*np.percentile(refit_aspects, [75, 25])))

    desc_ev = {
        "raw_J0": J_obs,
        "edge_lengths": mesh.lengths[mesh.interior],
        "edge_midpoints": mesh.midpoints[mesh.interior],
        "sigma_knn_obs": float(null_obs.sigma_knn_obs),
        "aspect_est": float(null_obs.aspect),
        "nugget_frac_est": float(null_obs.nugget_frac),
    }
    return CalibrationAwareInterfaceResult(
        statistical_evidence=stat_ev,
        descriptive_evidence=desc_ev,
        stability_evidence=None,
    )


def run_selective_adaptive_refit(
    mesh: Mesh,
    X: np.ndarray,
    Y: np.ndarray,
    cfg: HiBSOL1Config,
    seed: int = 0,
    b_stage1: int = 199,
    b_stage2: int = 499,
    trigger_lo: float = 0.01,
    trigger_hi: float = 0.15,
    tau_z: float = 2.0,
    plotting_pos: str = "hazen",
) -> CalibrationAwareInterfaceResult:
    """Two-stage selective adaptive refit screen (V8 Task 2.3).

    Runs fast `fixed_hazen` (B=199) first; triggers `refit_hazen` (B=499) ONLY when
    stage-1 p_cluster_global_fwer falls inside the borderline interval [trigger_lo, trigger_hi].
    """
    r1 = run_refit_parametric_bootstrap(
        mesh, X, Y, cfg, B=b_stage1, seed=seed, tau_z=tau_z,
        refit_null=False, plotting_pos=plotting_pos,
    )
    p1 = float(r1.statistical_evidence["p_cluster_global_fwer"])
    if trigger_lo <= p1 <= trigger_hi:
        r2 = run_refit_parametric_bootstrap(
            mesh, X, Y, cfg, B=b_stage2, seed=seed + 50000, tau_z=tau_z,
            refit_null=True, plotting_pos=plotting_pos,
        )
        r2.statistical_evidence["adaptive_triggered"] = True
        r2.statistical_evidence["stage1_p_fwer"] = p1
        return r2
    r1.statistical_evidence["adaptive_triggered"] = False
    r1.statistical_evidence["stage1_p_fwer"] = p1
    return r1

