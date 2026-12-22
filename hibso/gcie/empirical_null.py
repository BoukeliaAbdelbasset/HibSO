"""Full GCIE engine: null surrogates + LOO cluster max-stat FWER + normalized H_0 persistence (v5.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..geometry.triangulation import Mesh
from ..interface_inference.topological_persistence import compute_edge_persistence
from ..models.hibso_l1 import HiBSOL1Config, HiBSOL1Fit, HiBSOL1Model
from ..null_models.anisotropic_gp import fit_aniso_gp_null, generate_aniso_gp_surrogate
from ..null_models.conditional_simulation import fit_conditional_simulator, generate_conditional_surrogate
from ..null_models.moran_spectral import build_spatial_weights, generate_msr_surrogate, prepare_msr_basis
from ..null_models.residual_bootstrap import fit_residual_bootstrap, generate_residual_bootstrap_surrogate
from ..null_models.restricted_randomization import generate_restricted_permutation
from ..null_models.spde_conditional import (
    fit_spde_conditional,
    fit_wild_local_bootstrap,
    generate_spde_conditional_surrogate,
    generate_wild_local_surrogate,
)
from .cluster_inference import (
    _build_edge_adjacency,
    run_cluster_permutation_inference,
    standardize_obs_and_loo,
)
from .multiple_testing import benjamini_hochberg, benjamini_yekutieli, empirical_p_with_ci, max_stat_fwer_p

_MAD_SCALE = 1.482602218505602


def compute_gcie_full(
    mesh: Mesh,
    cfg: HiBSOL1Config,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    obs_fit: HiBSOL1Fit,
    null_family: str = "msr_singleton",
    detrend_mode: str = "linear",
    n_surrogates: int = 199,
    tau_z: float = 2.0,
    tau_grid: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0),
    stat_type: str = "excess_sum",
    compute_null_persistence: bool = True,
    max_persist_surr: int = 39,
    freeze_alpha: bool = True,
    standardize: str = "normal_scores",
    seed: int = 0,
    eps: float = 1e-6,
) -> dict[str, object]:
    """Run complete GCIE inference: edge stats, LOO cluster max-stat FWER, and null-normalized persistence."""
    X = np.asarray(X_train, dtype=np.float64)
    Y2 = np.asarray(Y_train, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    assert n_surrogates >= 9

    ops = obs_fit.ops
    ne = ops.n_edges
    J_obs = np.asarray(obs_fit.J0, dtype=np.float64)

    if null_family == "aniso_gp_rff":
        state = fit_aniso_gp_null(X, Y2, seed=seed)
        draw_fn = lambda b: generate_aniso_gp_surrogate(state, X, seed=seed + 1009 * b)
    elif null_family in {"msr_singleton", "msr_spde"}:
        state = prepare_msr_basis(X, Y2, k_nn=10, n_modes=None, detrend=detrend_mode, seed=seed)
        draw_fn = lambda b: generate_msr_surrogate(state, Y2, variant="singleton", multivariate=True, seed=seed + 1009 * b)
    elif null_family == "msr_bandlimited":
        state = prepare_msr_basis(X, Y2, k_nn=10, n_modes=None, detrend=detrend_mode, seed=seed)
        draw_fn = lambda b: generate_msr_surrogate(state, Y2, variant="singleton", multivariate=True, n_freeze_low=6, seed=seed + 1009 * b)
    elif null_family == "msr_pair":
        state = prepare_msr_basis(X, Y2, k_nn=10, n_modes=None, detrend=detrend_mode, seed=seed)
        draw_fn = lambda b: generate_msr_surrogate(state, Y2, variant="pair", multivariate=True, seed=seed + 1009 * b)
    elif null_family == "msr_triplet":
        state = prepare_msr_basis(X, Y2, k_nn=10, n_modes=None, detrend=detrend_mode, seed=seed)
        draw_fn = lambda b: generate_msr_surrogate(state, Y2, variant="triplet", multivariate=True, seed=seed + 1009 * b)
    elif null_family == "msr_univariate":
        state = prepare_msr_basis(X, Y2, k_nn=10, n_modes=None, detrend=detrend_mode, seed=seed)
        draw_fn = lambda b: generate_msr_surrogate(state, Y2, variant="singleton", multivariate=False, seed=seed + 1009 * b)
    elif null_family == "spde_cond_sim":
        W_sp = build_spatial_weights(X, k=10)
        state = fit_spde_conditional(mesh, X, Y2, W=W_sp, degree=cfg.degree, lam_grad=max(cfg.lam_grad * 6.0, 1e-2), seed=seed)
        draw_fn = lambda b: generate_spde_conditional_surrogate(state, seed=seed + 1009 * b)
    elif null_family == "wild_local_boot":
        W_sp = build_spatial_weights(X, k=10)
        state = fit_wild_local_bootstrap(mesh, X, Y2, W=W_sp, degree=cfg.degree, lam_grad=max(cfg.lam_grad * 6.0, 1e-2), seed=seed)
        draw_fn = lambda b: generate_wild_local_surrogate(state, seed=seed + 1009 * b)
    elif null_family == "restricted_density":
        draw_fn = lambda b: generate_restricted_permutation(X, Y2, n_strata=4, mode="density", seed=seed + 1009 * b)
    elif null_family == "conditional_sim":
        state = fit_conditional_simulator(mesh, X, Y2, degree=cfg.degree, lam_grad=max(cfg.lam_grad * 6.0, 1e-2), seed=seed)
        draw_fn = lambda b: generate_conditional_surrogate(state, seed=seed + 1009 * b)
    elif null_family == "residual_bootstrap":
        state = fit_residual_bootstrap(mesh, X, Y2, degree=cfg.degree, lam_grad=max(cfg.lam_grad * 6.0, 1e-2), n_grid=4)
        draw_fn = lambda b: generate_residual_bootstrap_surrogate(state, seed=seed + 1009 * b)
    elif null_family == "iid_permutation":
        rng_i = np.random.default_rng(seed)
        perms = [rng_i.permutation(len(Y2)) for _ in range(n_surrogates)]
        draw_fn = lambda b: Y2[perms[b]]
    else:
        raise ValueError(f"Unknown null_family: {null_family}")

    cfg_s = HiBSOL1Config(**cfg.to_dict())
    cfg_s.max_iter = cfg.max_iter
    if freeze_alpha:
        # Hold the regularization operator identical between observed & surrogate fields
        # so surrogate noise-estimator inflation cannot break null/observed exchangeability!
        cfg_s.noise_scale = False
        cfg_s.alpha0 = float(np.median(obs_fit.alpha0_eff))
        cfg_s.alpha1 = float(np.median(obs_fit.alpha1_eff))
    mod = HiBSOL1Model(mesh, cfg_s, ops=ops)
    B_tr = obs_fit.obs.B

    if freeze_alpha and bool(obs_fit.cfg.noise_scale):
        # Evaluate observed field with the exact same frozen operator used for all surrogates
        J_obs = np.asarray(mod.fit(X, Y2, B_train=B_tr).J0, dtype=np.float64)

    J_null = np.empty((n_surrogates, ne), dtype=np.float64)
    for b in range(n_surrogates):
        fb = mod.fit(X, draw_fn(b), B_train=B_tr)
        J_null[b] = fb.J0

    null_med = np.median(J_null, axis=0)
    null_mad = np.median(np.abs(J_null - null_med[None, :]), axis=0)
    # Exact pooled exchangeable normal scores (default) or log_mad / legacy mad
    z_gcie, Z_loo = standardize_obs_and_loo(J_obs, J_null, mode=standardize, eps=eps, seed=seed)

    exceed = np.sum(J_null >= J_obs[None, :], axis=0)
    p_emp, p_ci_lo, p_ci_hi = empirical_p_with_ci(exceed, n_surrogates, alpha=0.05)
    q_bh = benjamini_hochberg(p_emp)
    q_by = benjamini_yekutieli(p_emp)

    p_fwer_edge = max_stat_fwer_p(z_gcie, Z_loo)

    adj = _build_edge_adjacency(mesh)
    cluster_df, edge_cid, null_max = run_cluster_permutation_inference(
        mesh, J_obs, J_null, tau_z=tau_z, stat_type=stat_type, eps=eps,
        adj=adj, Z_loo=Z_loo, Z_obs=z_gcie, standardize=standardize,
    )
    edge_cluster_p = np.ones(ne, dtype=np.float64)
    if len(cluster_df) > 0:
        for _, r in cluster_df.iterrows():
            c_idx = int(r["cluster_id"])
            edge_cluster_p[edge_cid == c_idx] = float(r["p_fwer_cluster"])

    # Threshold sensitivity grid (cluster count & min FWER p)
    sens_rows = []
    for t in tau_grid:
        cdf_t, _, _ = run_cluster_permutation_inference(
            mesh, J_obs, J_null, tau_z=float(t), stat_type=stat_type, eps=eps,
            adj=adj, Z_loo=Z_loo, Z_obs=z_gcie, standardize=standardize,
        )
        sens_rows.append({
            "tau_z": float(t),
            "n_clusters": int(len(cdf_t)),
            "n_sig_fwer05": int((cdf_t["p_fwer_cluster"] <= 0.05).sum()) if len(cdf_t) else 0,
            "min_p_fwer": float(cdf_t["p_fwer_cluster"].min()) if len(cdf_t) else 1.0,
        })

    # Null-normalized H_0 topological persistence ratio (v5.1 upgrade!)
    persist_info = {"obs_max_life_raw": float("nan"), "null_max_life_med": float("nan"), "life_ratio_raw": float("nan"), "obs_max_life_gcie": float("nan"), "null_max_life_gcie_med": float("nan"), "life_ratio_gcie": float("nan")}
    if compute_null_persistence:
        _, bar_obs_raw = compute_edge_persistence(mesh, J_obs, n_thresholds=18)
        obs_life_raw = float(bar_obs_raw["lifetime"].max()) if len(bar_obs_raw) else 0.0
        _, bar_obs_z = compute_edge_persistence(mesh, np.maximum(z_gcie, 0.0), n_thresholds=18)
        obs_life_z = float(bar_obs_z["lifetime"].max()) if len(bar_obs_z) else 0.0
        n_p = min(n_surrogates, max_persist_surr)
        p_idx = np.linspace(0, n_surrogates - 1, n_p, dtype=int)
        nl_raw, nl_z = [], []
        for bi in p_idx:
            _, br = compute_edge_persistence(mesh, J_null[bi], n_thresholds=18)
            nl_raw.append(float(br["lifetime"].max()) if len(br) else 0.0)
            _, bz = compute_edge_persistence(mesh, np.maximum(Z_loo[bi], 0.0), n_thresholds=18)
            nl_z.append(float(bz["lifetime"].max()) if len(bz) else 0.0)
        med_r = max(float(np.median(nl_raw)), 1e-12)
        med_z = max(float(np.median(nl_z)), 1e-12)
        persist_info = {
            "obs_max_life_raw": obs_life_raw,
            "null_max_life_med": med_r,
            "life_ratio_raw": obs_life_raw / med_r,
            "obs_max_life_gcie": obs_life_z,
            "null_max_life_gcie_med": med_z,
            "life_ratio_gcie": obs_life_z / med_z,
        }

    edge_df = pd.DataFrame({
        "edge_idx": np.arange(ne, dtype=np.int64),
        "null_family": null_family,
        "detrend_mode": detrend_mode,
        "n_surrogates": int(n_surrogates),
        "J0_obs": J_obs,
        "J0_null_median": null_med,
        "J0_null_mad": null_mad,
        "Z_gcie": z_gcie,
        "p_emp": p_emp,
        "p_emp_ci_lo": p_ci_lo,
        "p_emp_ci_hi": p_ci_hi,
        "q_bh": q_bh,
        "q_by": q_by,
        "p_fwer_edge": p_fwer_edge,
        "cluster_id": edge_cid,
        "p_fwer_cluster": edge_cluster_p,
    })
    assert np.all(np.isfinite(edge_df[["J0_obs", "Z_gcie", "p_emp", "q_by", "p_fwer_cluster"]].to_numpy()))
    return {
        "edge_df": edge_df,
        "cluster_df": cluster_df,
        "sensitivity_df": pd.DataFrame(sens_rows),
        "J_null": J_null,
        "Z_loo": Z_loo,
        "null_max_stats": null_max,
        "persistence": persist_info,
    }
