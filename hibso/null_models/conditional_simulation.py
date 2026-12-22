"""Model-based conditional simulation null (Null C).

MATH_SPEC
---------
Under the smooth / no-interface null hypothesis H_0, fit a smooth continuous spline model
(HiBSO-L1 with alpha0 = alpha1 = 0, i.e. NO jump-sparsity allowance — smooth interior field)
producing mu_hat(X) and training residuals R = Y - mu_hat(X).

Estimate:
  1. Smooth heteroscedastic local scale sigma_i via local kNN residual MAD.
  2. Standardized residuals E = R / sigma_i and cross-gene covariance Sigma_G.
  3. Empirical spatial correlation range rho_sp from pairwise residual products at small lags.

Simulate correlated Gaussian residuals via a low-rank Nystrom / landmark RBF correlation
factorization L (keeping runtime O(N * m^2) even for N > 8,000!) multiplied by local
scale sigma_i and cross-gene Cholesky factor L_G:

    Y_null = mu_hat(X) + sigma_i * (E_corr @ L_G^T),

plus an independent nugget component matching the estimated short-range noise fraction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.triangulation import Mesh
from ..models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from ..models.noise_estimators import estimate_noise_local_heteroscedastic


@dataclass
class ConditionalSimModel:
    """Pre-fitted smooth no-interface conditional simulator."""

    mu_hat: np.ndarray        # (N, G) smooth field mean
    sigma_loc: np.ndarray     # (N, 1) local heteroscedastic scale
    L_gene: np.ndarray        # (G, G) cross-gene Cholesky factor
    Z_spatial: np.ndarray     # (N, m) spatial correlation factor matrix (cov ~ Z Z^T)
    nugget_sd: float          # fraction of residual variance treated as i.i.d. nugget
    corr_sd: float            # fraction treated as spatially correlated
    n_landmarks: int


def _estimate_spatial_corr(X: np.ndarray, E_std: np.ndarray, max_pairs: int = 4000, seed: int = 0) -> tuple[float, float]:
    """Estimate (corr_frac, length_scale) from short-lag standardized residual correlation."""
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    kk = min(16, N)
    dists, idxs = cKDTree(X).query(X, k=kk)
    med_h = float(np.maximum(np.median(dists[:, 1]), 1e-4))
    sub = rng.choice(N, size=min(N, max_pairs // 4), replace=False)
    e1 = E_std[sub, 0]
    e2 = E_std[idxs[sub, 1:5], 0]
    # Short-range lag-1 correlation (clipped cleanly to [0, 0.85])
    num = float(np.mean(e1[:, None] * e2))
    den = float(np.maximum(np.var(E_std[:, 0]), 1e-8))
    rho1 = float(np.clip(num / den, 0.0, 0.85))
    # Length scale spanning ~3 median spacings scaled by correlation strength
    ls = float(med_h * (2.0 + 4.0 * rho1))
    return rho1, ls


def fit_conditional_simulator(
    mesh: Mesh,
    X: np.ndarray,
    Y: np.ndarray,
    degree: int = 1,
    lam_grad: float = 2e-2,
    n_landmarks: int = 180,
    seed: int = 0,
) -> ConditionalSimModel:
    """Fit smooth no-interface spline + heteroscedastic spatial residual covariance."""
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    N, G = Y2.shape
    assert N >= 25, "Need >=25 observations for conditional simulation"

    # Strong H1 smoothness & zero discontinuity allowance for H_0 smooth field
    cfg = HiBSOL1Config(
        degree=degree,
        lam_grad=(lam_grad if degree == 1 else 0.0),
        lam_bend=(0.0 if degree == 1 else lam_grad),
        alpha0=0.0,
        alpha1=0.0,
        noise_scale=False,
        max_iter=3,
    )
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y2)
    mu_hat, inside = fit.predict(X, snap=True)
    ok = inside & np.all(np.isfinite(mu_hat), axis=1)
    if not np.all(ok):
        mu_hat = np.where(ok[:, None], mu_hat, np.mean(Y2, axis=0, keepdims=True))
    R = Y2 - mu_hat

    # Heteroscedastic local residual scale (smoothed across 25 neighbors)
    sig_raw = estimate_noise_local_heteroscedastic(X, R, k=min(25, N), floor_frac=0.25)
    sig = sig_raw[:, None]
    E = R / np.maximum(sig, 1e-6)
    E = E - np.mean(E, axis=0, keepdims=True)

    # Cross-gene covariance Cholesky (tiny jitter for PSD safety)
    cov_g = np.cov(E.T) if G > 1 else np.array([[float(np.var(E[:, 0]))]])
    if cov_g.ndim == 0:
        cov_g = cov_g.reshape(1, 1)
    eig_min = float(np.min(np.linalg.eigvalsh(cov_g)))
    if eig_min < 1e-6:
        cov_g = cov_g + (1e-6 - eig_min) * np.eye(G)
    L_gene = np.linalg.cholesky(cov_g)

    corr_frac, ls = _estimate_spatial_corr(X, E, seed=seed)
    nugget_sd = float(np.sqrt(max(1.0 - corr_frac, 0.05)))
    corr_sd = float(np.sqrt(max(corr_frac, 0.0)))

    # Low-rank Nystrom factor of Gaussian spatial correlation kernel
    rng = np.random.default_rng(seed)
    m = min(n_landmarks, N)
    lm_idx = rng.choice(N, size=m, replace=False)
    Xm = X[lm_idx]
    d_nm = np.sum((X[:, None, :] - Xm[None, :, :]) ** 2, axis=2)
    d_mm = np.sum((Xm[:, None, :] - Xm[None, :, :]) ** 2, axis=2)
    K_nm = np.exp(-0.5 * d_nm / max(ls * ls, 1e-8))
    K_mm = np.exp(-0.5 * d_mm / max(ls * ls, 1e-8)) + 1e-5 * np.eye(m)
    evals, evecs = np.linalg.eigh(K_mm)
    pos = evals > 1e-6
    inv_sqrt = evecs[:, pos] * (1.0 / np.sqrt(evals[pos]))[None, :]
    Z_sp = K_nm @ inv_sqrt
    # Normalize each row to unit marginal variance of correlated field
    rn = np.sqrt(np.maximum(np.sum(Z_sp**2, axis=1, keepdims=True), 1e-8))
    Z_sp = Z_sp / rn

    return ConditionalSimModel(
        mu_hat=mu_hat,
        sigma_loc=sig,
        L_gene=L_gene,
        Z_spatial=Z_sp,
        nugget_sd=nugget_sd,
        corr_sd=corr_sd,
        n_landmarks=int(Z_sp.shape[1]),
    )


def generate_conditional_surrogate(model: ConditionalSimModel, seed: int = 0) -> np.ndarray:
    """Draw one conditionally simulated smooth-null realization preserving local noise & cov."""
    rng = np.random.default_rng(seed)
    N = model.mu_hat.shape[0]
    G = model.mu_hat.shape[1]
    E_nug = rng.standard_normal((N, G))
    if model.corr_sd > 1e-6:
        U_sp = rng.standard_normal((model.n_landmarks, G))
        E_cor = model.Z_spatial @ U_sp
        E = model.corr_sd * E_cor + model.nugget_sd * E_nug
    else:
        E = model.nugget_sd * E_nug
    # Apply cross-gene correlation factor
    return model.mu_hat + model.sigma_loc * (E @ model.L_gene.T)

