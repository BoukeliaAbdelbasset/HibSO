"""Expanded quantitative diagnostics for spatial null-model fidelity & calibration (HiBSO v5.1)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, spearmanr

from .moran_spectral import MSRBasis, build_spatial_weights, morans_i


def _directional_lag_corr(X: np.ndarray, y: np.ndarray, axis: int, k: int = 8) -> float:
    """Lag-1 correlation weighted along a chosen spatial axis (x=0 or y=1) to probe anisotropy."""
    y = y - np.mean(y)
    if np.std(y) < 1e-12:
        return 0.0
    tree = cKDTree(X)
    dists, idxs = tree.query(X, k=min(k + 1, len(X)))
    d_vec = X[idxs[:, 1:]] - X[:, None, :]
    d_norm = np.maximum(np.linalg.norm(d_vec, axis=2), 1e-12)
    align = np.abs(d_vec[:, :, axis]) / d_norm
    w = align * (align > 0.7)
    w_sum = np.maximum(w.sum(axis=1), 1e-12)
    lag = (w * y[idxs[:, 1:]]).sum(axis=1) / w_sum
    if np.std(lag) < 1e-12:
        return 0.0
    return float(np.corrcoef(y, lag)[0, 1])


def _local_variance_profile(X: np.ndarray, y: np.ndarray, k: int = 16) -> np.ndarray:
    tree = cKDTree(X)
    _, idxs = tree.query(X, k=min(k, len(X)))
    return np.var(y[idxs], axis=1)


def evaluate_null_fidelity(
    X: np.ndarray,
    Y_obs: np.ndarray,
    Y_surr: np.ndarray,
    W=None,
    basis: MSRBasis | None = None,
) -> dict[str, float]:
    """Evaluate preservation of Moran's I, MEM spectrum, marginal KS, cov, heteroscedasticity & anisotropy."""
    X = np.asarray(X, dtype=np.float64)
    Yo = np.asarray(Y_obs, dtype=np.float64)
    Ys = np.asarray(Y_surr, dtype=np.float64)
    if Yo.ndim == 1:
        Yo = Yo[:, None]
    if Ys.ndim == 1:
        Ys = Ys[:, None]
    if W is None:
        W = build_spatial_weights(X, k=10)

    G = Yo.shape[1]
    mi_obs = float(np.mean([morans_i(Yo[:, g], W) for g in range(G)]))
    mi_sur = float(np.mean([morans_i(Ys[:, g], W) for g in range(G)]))
    ks_vals = [float(ks_2samp(Yo[:, g], Ys[:, g]).statistic) for g in range(G)]

    if G > 1:
        c_obs = np.corrcoef(Yo.T)
        c_sur = np.corrcoef(Ys.T)
        cov_err = float(np.linalg.norm(c_obs - c_sur, ord="fro") / G)
    else:
        cov_err = 0.0

    # Variance & mean preservation
    v_obs = np.maximum(np.var(Yo, axis=0), 1e-12)
    v_sur = np.var(Ys, axis=0)
    var_ratio = float(np.mean(v_sur / v_obs))
    mean_abs_err = float(np.mean(np.abs(np.mean(Ys, axis=0) - np.mean(Yo, axis=0))))

    # MEM spatial spectrum relative L2 error (if basis provided)
    if basis is not None and basis.V.shape[1] >= 2:
        yo_c = Yo - Yo.mean(axis=0, keepdims=True)
        ys_c = Ys - Ys.mean(axis=0, keepdims=True)
        spec_o = np.sum((basis.V.T @ yo_c) ** 2, axis=1)
        spec_s = np.sum((basis.V.T @ ys_c) ** 2, axis=1)
        spectrum_rel_err = float(np.linalg.norm(spec_s - spec_o) / max(float(np.linalg.norm(spec_o)), 1e-12))
    else:
        spectrum_rel_err = float("nan")

    # Multi-scale lag-1 correlation error
    w_norm = W.toarray() if W.shape[0] <= 1200 else None
    if w_norm is not None:
        rs = np.maximum(w_norm.sum(axis=1, keepdims=True), 1e-12)
        W1 = w_norm / rs
        yo_c = Yo[:, 0] - Yo[:, 0].mean()
        ys_c = Ys[:, 0] - Ys[:, 0].mean()
        s1_o = float(np.corrcoef(yo_c, W1 @ yo_c)[0, 1]) if np.std(W1 @ yo_c) > 1e-12 else 0.0
        s1_s = float(np.corrcoef(ys_c, W1 @ ys_c)[0, 1]) if np.std(W1 @ ys_c) > 1e-12 else 0.0
        lag1_err = abs(s1_o - s1_s)
    else:
        lag1_err = abs(mi_obs - mi_sur)

    # Local heteroscedasticity preservation (correlation of local variance profiles)
    lv_o = _local_variance_profile(X, Yo[:, 0])
    lv_s = _local_variance_profile(X, Ys[:, 0])
    if np.std(lv_o) > 1e-12 and np.std(lv_s) > 1e-12:
        heterosced_rho = float(spearmanr(lv_o, lv_s).statistic)
    else:
        heterosced_rho = 0.0

    # Anisotropy preservation (|r_x - r_y| difference)
    ax_o = _directional_lag_corr(X, Yo[:, 0], axis=0) - _directional_lag_corr(X, Yo[:, 0], axis=1)
    ax_s = _directional_lag_corr(X, Ys[:, 0], axis=0) - _directional_lag_corr(X, Ys[:, 0], axis=1)
    anisotropy_err = abs(ax_o - ax_s)

    return {
        "moran_i_obs": mi_obs,
        "moran_i_surr": mi_sur,
        "moran_i_abs_err": abs(mi_obs - mi_sur),
        "lag1_corr_abs_err": float(lag1_err),
        "spectrum_rel_err": spectrum_rel_err,
        "ks_stat_mean": float(np.mean(ks_vals)),
        "cov_frob_err": cov_err,
        "var_ratio": var_ratio,
        "mean_abs_err": mean_abs_err,
        "heterosced_rho": heterosced_rho,
        "anisotropy_err": float(anisotropy_err),
    }
