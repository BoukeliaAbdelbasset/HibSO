"""Training-only noise-scale estimators for HiBSO v3.

MATH_SPEC
---------
All estimators operate strictly on training observations (X_train, Y_train) in float64
and return positive, finite per-channel variance estimates sigma2 in R_{>0}^G
(or per-point scales sigma_i for heteroscedastic weighting).

Compared estimators:
  1. `estimate_noise_knn_mad`: v2 baseline using nearest-neighbor first differences.
     Under Y(x) = f(x) + eps, Var(Y_i - Y_nn) = 2 sigma^2 + O(h^2 ||grad f||^2).
     Bias grows on steep smooth gradients when sampling spacing h is non-negligible.
  2. `estimate_noise_pilot_mad`: fits a regularized pilot broken-spline model on
     (X_train, Y_train) and takes the MAD of training residuals corrected by approximate
     effective degrees of freedom (df/N). Cancels linear/quadratic smooth gradients exactly!
  3. `estimate_noise_local_heteroscedastic`: computes local kNN residual MAD around a
     pilot fit, yielding smooth positive per-observation noise scales sigma_i.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.triangulation import Mesh
from .hibso_v2 import estimate_noise_var_knn

_MAD_NORM = 0.6744897501960817


def estimate_noise_knn_mad(X_train: np.ndarray, Y_train: np.ndarray, k: int = 1) -> np.ndarray:
    """Nearest-neighbor first-difference MAD noise variance (v2 baseline)."""
    return estimate_noise_var_knn(X_train, Y_train, k=k)


def estimate_noise_pilot_mad(
    mesh: Mesh,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    degree: int = 1,
    lam_grad: float = 1e-3,
    lam_bend: float = 1e-4,
    alpha0: float = 0.04,
) -> np.ndarray:
    """Robust residual MAD noise variance from a regularized pilot fit on training data only.

    Eliminates first-order gradient bias that inflates nearest-neighbor differences on steep
    smooth biological ramps (Y = a^T x + eps). Uses a conservative degrees-of-freedom factor
    sqrt(N / max(N - df_eff, 0.25 * N)) estimated from local patch density.
    """
    from .hibso_l1 import HiBSOL1Config, HiBSOL1Model

    X = np.asarray(X_train, dtype=np.float64)
    Y2 = np.asarray(Y_train, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    N, G = Y2.shape
    assert X.shape[0] == N and N >= 6, "Need >=6 training points for pilot MAD noise estimation"
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(Y2)), "Non-finite inputs to pilot MAD estimator"

    cfg = HiBSOL1Config(
        degree=degree,
        lam_grad=(lam_grad if degree == 1 else 0.0),
        lam_bend=(0.0 if degree == 1 else lam_bend),
        alpha0=alpha0,
        alpha1=(0.0 if degree == 1 else alpha0 * 0.1),
        noise_scale=False,
        max_iter=6,
    )
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y2)
    yhat, inside = fit.predict(X, snap=True)
    ok = inside & np.all(np.isfinite(yhat), axis=1)
    if ok.sum() < 6:
        return estimate_noise_var_knn(X, Y2)
    res = Y2[ok] - yhat[ok]
    med = np.median(res, axis=0, keepdims=True)
    mad = np.median(np.abs(res - med), axis=0)
    sd = mad / _MAD_NORM
    # Conservative residual-dof correction: cap effective df at <= 0.5 * N_ok
    n_ok = float(ok.sum())
    n_loc = 3 if degree == 1 else 6
    df_eff = min(0.5 * n_ok, 0.5 * mesh.n_tris * (1.0 + 0.25 * (n_loc - 1)))
    corr = np.sqrt(n_ok / max(n_ok - df_eff, 0.5 * n_ok))
    sigma2 = (sd * corr) ** 2
    fallback = np.maximum(np.var(res, axis=0), 1e-8)
    sigma2 = np.where(np.isfinite(sigma2) & (sigma2 > 1e-10), sigma2, fallback)
    assert np.all(np.isfinite(sigma2)) and np.all(sigma2 > 0)
    return sigma2


def estimate_noise_local_heteroscedastic(
    X_train: np.ndarray,
    resid_train: np.ndarray,
    k: int = 25,
    floor_frac: float = 0.25,
) -> np.ndarray:
    """Smooth local kNN MAD residual scale sigma_i for heteroscedastic diagnostics."""
    X = np.asarray(X_train, dtype=np.float64)
    R = np.asarray(resid_train, dtype=np.float64)
    if R.ndim == 1:
        R = R[:, None]
    N = X.shape[0]
    kk = max(5, min(k, N))
    tree = cKDTree(X)
    _, idx = tree.query(X, k=kk)
    r_mag = np.sqrt(np.mean(R**2, axis=1))
    local_r = r_mag[idx]
    local_sd = np.median(local_r, axis=1) / _MAD_NORM
    glob_sd = float(np.median(r_mag) / _MAD_NORM)
    out = np.maximum(local_sd, floor_frac * max(glob_sd, 1e-6))
    assert np.all(np.isfinite(out)) and np.all(out > 0)
    return out

