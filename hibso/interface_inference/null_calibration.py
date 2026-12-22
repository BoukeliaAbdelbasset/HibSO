"""Geometry-Conditioned Interface Evidence (GCIE) via spatially constrained null calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..geometry.triangulation import Mesh
from ..models.hibso_l1 import HiBSOL1Config, HiBSOL1Fit, HiBSOL1Model
from ..null_models.conditional_simulation import fit_conditional_simulator, generate_conditional_surrogate
from ..null_models.moran_spectral import generate_msr_surrogate, prepare_msr_basis
from ..null_models.residual_bootstrap import fit_residual_bootstrap, generate_residual_bootstrap_surrogate
from ..null_models.restricted_randomization import generate_restricted_permutation
from .multiple_testing import benjamini_hochberg, benjamini_yekutieli, max_stat_fwer_p

_MAD_SCALE = 1.482602218505602


def compute_null_calibrated_evidence(
    mesh: Mesh,
    cfg: HiBSOL1Config,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    obs_fit: HiBSOL1Fit,
    null_family: str = "conditional_sim",
    n_surrogates: int = 39,
    seed: int = 0,
    eps: float = 1e-6,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Run B spatially constrained null surrogates repeating full HiBSO-L1 fit + edge scoring.

    Returns
    -------
    df : DataFrame with separate columns:
        `J0_obs`, `J0_null_median`, `J0_null_mad`, `Z_null`, `p_emp`, `q_bh`, `q_by`, `p_fwer_max`
    J_null_mat : (B, n_edges) float64 matrix of null edge jump norms.
    """
    X = np.asarray(X_train, dtype=np.float64)
    Y2 = np.asarray(Y_train, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    assert n_surrogates >= 9, "Need >=9 surrogates for empirical p-value computation"

    ops = obs_fit.ops
    ne = ops.n_edges
    J_obs = np.asarray(obs_fit.J0, dtype=np.float64)

    # Fit null generator strictly on training data once per slide
    if null_family == "msr_pair":
        gen_state = prepare_msr_basis(X, Y2, k_nn=10, n_modes=min(50, len(X) - 4), detrend=True)
        draw_fn = lambda b: generate_msr_surrogate(gen_state, Y2, variant="pair", multivariate=True, seed=seed + 1009 * b)
    elif null_family == "msr_singleton":
        gen_state = prepare_msr_basis(X, Y2, k_nn=10, n_modes=min(50, len(X) - 4), detrend=True)
        draw_fn = lambda b: generate_msr_surrogate(gen_state, Y2, variant="singleton", multivariate=True, seed=seed + 1009 * b)
    elif null_family == "restricted_density":
        draw_fn = lambda b: generate_restricted_permutation(X, Y2, n_strata=4, mode="density", seed=seed + 1009 * b)
    elif null_family == "conditional_sim":
        gen_state = fit_conditional_simulator(mesh, X, Y2, degree=cfg.degree, lam_grad=max(cfg.lam_grad * 6.0, 1e-2), seed=seed)
        draw_fn = lambda b: generate_conditional_surrogate(gen_state, seed=seed + 1009 * b)
    elif null_family == "residual_bootstrap":
        gen_state = fit_residual_bootstrap(mesh, X, Y2, degree=cfg.degree, lam_grad=max(cfg.lam_grad * 6.0, 1e-2), n_grid=4)
        draw_fn = lambda b: generate_residual_bootstrap_surrogate(gen_state, seed=seed + 1009 * b)
    elif null_family == "iid_permutation":
        rng_i = np.random.default_rng(seed)
        perms = [rng_i.permutation(len(Y2)) for _ in range(n_surrogates)]
        draw_fn = lambda b: Y2[perms[b]]
    else:
        raise ValueError(f"Unknown null_family: {null_family}")

    cfg_s = HiBSOL1Config(**cfg.to_dict())
    cfg_s.max_iter = min(cfg.max_iter, 10)
    mod = HiBSOL1Model(mesh, cfg_s, ops=ops)
    # Reuse fixed observation matrix B_train for speed
    B_tr = obs_fit.obs.B

    J_null = np.empty((n_surrogates, ne), dtype=np.float64)
    for b in range(n_surrogates):
        Yb = draw_fn(b)
        fb = mod.fit(X, Yb, B_train=B_tr)
        J_null[b] = fb.J0

    null_med = np.median(J_null, axis=0)
    null_mad = np.median(np.abs(J_null - null_med[None, :]), axis=0)
    z_null = (J_obs - null_med) / (_MAD_SCALE * null_mad + eps)

    # Exact finite-sample upper-tail empirical p-value (never 0; resolution = 1/(B+1))
    p_emp = (1.0 + np.sum(J_null >= J_obs[None, :], axis=0)) / (n_surrogates + 1.0)
    q_bh = benjamini_hochberg(p_emp)
    q_by = benjamini_yekutieli(p_emp)
    # Max-statistic FWER uses standardized excess Z_null to prevent long/sparse edges dominating max(J)
    z_null_mat = (J_null - null_med[None, :]) / (_MAD_SCALE * null_mad[None, :] + eps)
    p_fwer = max_stat_fwer_p(z_null, z_null_mat)

    df = pd.DataFrame({
        "edge_idx": np.arange(ne, dtype=np.int64),
        "null_family": null_family,
        "n_surrogates": int(n_surrogates),
        "J0_obs": J_obs,
        "J0_null_median": null_med,
        "J0_null_mad": null_mad,
        "Z_null": z_null,
        "p_emp": p_emp,
        "q_bh": q_bh,
        "q_by": q_by,
        "p_fwer_max": p_fwer,
    })
    assert np.all(np.isfinite(df[["J0_obs", "J0_null_median", "Z_null", "p_emp", "q_by"]].to_numpy()))
    return df, J_null

