"""Sparse Matérn-SPDE conditional simulation & locally-weighted wild residual bootstrap (Phase 1).

MATH_SPEC
---------
Given irregular coordinates X in R^{N x 2}, build a symmetric Gaussian kNN graph weight
matrix W (zero diagonal) and unnormalized combinatorial graph Laplacian L = D - W (strictly
PSD). For any shift kappa > 0, the sparse graph-Matérn precision operator

    Q(kappa) = kappa^2 I + L

is strictly SPD and scales cleanly to N = 12,000+ via one cached sparse LU factorization.
Applying Q(kappa)^{-1} twice produces a smoother Matérn-like field (nu ~ 1) whose spatial
autocorrelation (Moran's I) increases monotonically as kappa decreases. We calibrate kappa
by 1D bisection in log-space so generated fields match the target empirical Moran's I.

Two scalable null families are provided:
  1. `spde_cond_sim`: Fits a smooth no-interface spline baseline mu_hat(X) (alpha0=alpha1=0),
     estimates local heteroscedastic scale sigma_loc(X) and cross-gene Cholesky L_gene, and
     simulates correlated residuals directly from Q(kappa)^{-2} scaled by sigma_loc and L_gene.
  2. `wild_local_boot`: Fits smooth no-interface spline baseline mu_hat(X), forms residuals
     R = Y - mu_hat(X), and multiplies R pointwise by a smooth spatially correlated unit-variance
     weight field w(X) drawn from Q(kappa)^{-2} (preserving exact local heteroscedasticity |R_i|,
     anisotropy, and cross-gene covariance while breaking coherent 1D step discontinuities).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..geometry.triangulation import Mesh
from ..models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from ..models.noise_estimators import estimate_noise_local_heteroscedastic


def _build_laplacian(W: sp.csr_matrix) -> sp.csc_matrix:
    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sp.diags(deg, format="csc") - W.tocsc()
    return L


@dataclass
class SPDEFactor:
    """Cached sparse graph-Matérn precision factor for fast repeated sampling."""

    W: sp.csr_matrix
    L: sp.csc_matrix
    kappa: float
    lu: spla.SuperLU
    row_scale: np.ndarray   # (N, 1) marginal std normalization (estimated once via probe draws)
    smooth_steps: int       # 1 for Q^{-1}, 2 for Q^{-2} (Matérn-like nu~1)
    n_obs: int


def _morans_i_fast(y: np.ndarray, W: sp.csr_matrix) -> float:
    yc = y - np.mean(y)
    den = float(np.dot(yc, yc))
    s0 = float(W.sum())
    if den < 1e-18 or s0 < 1e-18:
        return 0.0
    return (len(y) / s0) * (float(yc @ (W @ yc)) / den)


def calibrate_spde_factor(
    W: sp.csr_matrix,
    target_moran_i: float,
    smooth_steps: int = 2,
    n_probe: int = 6,
    seed: int = 0,
) -> SPDEFactor:
    """Calibrate kappa in (kappa^2 I + L) by 1D log-bisection to match target Moran's I."""
    N = W.shape[0]
    L = _build_laplacian(W)
    I_sp = sp.eye(N, format="csc", dtype=np.float64)
    target = float(np.clip(target_moran_i, 0.02, 0.96))

    # Fixed probe noise makes bisection deterministic and smooth
    rng = np.random.default_rng(seed)
    Z_probe = rng.standard_normal((N, max(2, n_probe)))

    def _eval_kappa(log_k: float) -> tuple[float, spla.SuperLU]:
        k = float(np.exp(log_k))
        Q = (k * k) * I_sp + L
        lu = spla.splu(Q.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        U = Z_probe.copy()
        for _ in range(smooth_steps):
            U = lu.solve(U)
        mi = float(np.mean([_morans_i_fast(U[:, j], W) for j in range(U.shape[1])]))
        return mi, lu

    # Note: Moran's I is DECREASING in log_k
    lo, hi = np.log(0.05), np.log(12.0)
    mi_lo, lu_lo = _eval_kappa(lo)
    mi_hi, lu_hi = _eval_kappa(hi)
    if target >= mi_lo:
        best_k, best_lu = float(np.exp(lo)), lu_lo
    elif target <= mi_hi:
        best_k, best_lu = float(np.exp(hi)), lu_hi
    else:
        best_k, best_lu = float(np.exp(0.5 * (lo + hi))), lu_lo
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            mi_m, lu_m = _eval_kappa(mid)
            best_k, best_lu = float(np.exp(mid)), lu_m
            if abs(mi_m - target) < 0.025:
                break
            if mi_m > target:
                lo = mid
            else:
                hi = mid

    # Estimate marginal std per node across small Hutchinson probe batch (unit-variance draws)
    Z_var = rng.standard_normal((N, 12))
    U_var = Z_var.copy()
    for _ in range(smooth_steps):
        U_var = best_lu.solve(U_var)
    U_var = U_var - np.mean(U_var, axis=0, keepdims=True)
    # Global RMS scale keeps relative spatial variance isotropic & stable
    g_std = float(np.maximum(np.std(U_var), 1e-12))
    row_scale = np.full((N, 1), 1.0 / g_std, dtype=np.float64)

    return SPDEFactor(
        W=W,
        L=L,
        kappa=best_k,
        lu=best_lu,
        row_scale=row_scale,
        smooth_steps=smooth_steps,
        n_obs=N,
    )


def calibrate_spde_factor_rayleigh(
    W: sp.csr_matrix,
    target_rayleigh: float,
    smooth_steps: int = 2,
    n_probe: int = 6,
    V_orth: np.ndarray | None = None,
    seed: int = 0,
) -> SPDEFactor:
    """Calibrate kappa in (kappa^2 I + L) by 1D log-bisection to match exact Rayleigh(L, u).

    Avoids the [0.02, 0.96] Moran's I clipping ceiling that caused white-noise inflation on
    large-N smooth fields (N >= 1500). Rayleigh(L, u) = (u^T L u) / (u^T u) is strictly
    increasing in log(kappa), scaling cleanly from smooth GP modes up to white noise (mean deg).
    When `V_orth` is supplied, probe draws are projected orthogonal to `V_orth` BEFORE evaluating
    Rayleigh(L, u) so the orthogonal tail matches `lam_rp` with zero high-frequency inflation.
    """
    N = W.shape[0]
    L = _build_laplacian(W)
    I_sp = sp.eye(N, format="csc", dtype=np.float64)
    mean_deg = float(np.mean(L.diagonal()))
    target = float(np.clip(target_rayleigh, 1e-4, max(0.98 * mean_deg, 1e-3)))

    rng = np.random.default_rng(seed)
    Z_probe = rng.standard_normal((N, max(2, n_probe)))
    use_orth = V_orth is not None and V_orth.shape[1] > 0

    def _eval_kappa(log_k: float) -> tuple[float, spla.SuperLU]:
        k = float(np.exp(log_k))
        Q = (k * k) * I_sp + L
        lu = spla.splu(Q.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        U = Z_probe.copy()
        for _ in range(smooth_steps):
            U = lu.solve(U)
        U = U - np.mean(U, axis=0, keepdims=True)
        if use_orth:
            U = U - V_orth @ (V_orth.T @ U)
        LU = L @ U
        rays = np.sum(U * LU, axis=0) / np.maximum(np.sum(U * U, axis=0), 1e-18)
        return float(np.mean(rays)), lu

    # Rayleigh(L, u) is strictly INCREASING in log_k
    lo, hi = np.log(0.02), np.log(20.0)
    r_lo, lu_lo = _eval_kappa(lo)
    r_hi, lu_hi = _eval_kappa(hi)
    if target <= r_lo:
        best_k, best_lu = float(np.exp(lo)), lu_lo
    elif target >= r_hi:
        best_k, best_lu = float(np.exp(hi)), lu_hi
    else:
        best_k, best_lu = float(np.exp(0.5 * (lo + hi))), lu_lo
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            r_m, lu_m = _eval_kappa(mid)
            best_k, best_lu = float(np.exp(mid)), lu_m
            if abs(np.log(max(r_m, 1e-12)) - np.log(target)) < 0.08:
                break
            if r_m < target:
                lo = mid
            else:
                hi = mid

    row_scale = np.ones((N, 1), dtype=np.float64)
    return SPDEFactor(
        W=W,
        L=L,
        kappa=best_k,
        lu=best_lu,
        row_scale=row_scale,
        smooth_steps=smooth_steps,
        n_obs=N,
    )


def estimate_loclin_noise_envelope(
    X: np.ndarray,
    R: np.ndarray,
    k_fit: int = 12,
    k_smooth: int = 45,
    floor_frac: float = 0.25,
) -> tuple[np.ndarray, dict[str, float]]:
    """Trend- and density-invariant, step-immune local noise scale via LOO local-linear residuals.

    Returns `(sigma_loc, diag)` where `sigma_loc` has shape `(N, 1)` and `diag` reports
    `p90_p10`, `nug_var_frac`, and `lin_r2` so callers only enable variance-envelope
    pre-whitening when genuine spatial heteroscedasticity is present (not on sharp steps).
    """
    from scipy.spatial import cKDTree

    X = np.asarray(X, dtype=np.float64)
    R2 = np.asarray(R, dtype=np.float64)
    if R2.ndim == 1:
        R2 = R2[:, None]
    N = X.shape[0]
    tree = cKDTree(X)
    kf = min(max(k_fit, 6), N)
    ks = min(max(k_smooth, 9), N)
    _, idxf = tree.query(X, k=kf)
    _, idxs = tree.query(X, k=ks)

    # Ridge-stabilized local linear residual at each node (mean |e| across channels)
    res_abs = np.empty(N, dtype=np.float64)
    reg = np.diag([1e-8, 1e-3, 1e-3])
    for i in range(N):
        nb = idxf[i, 1:]
        dx = X[nb] - X[i]
        sc = max(float(np.std(dx)), 1e-9)
        A = np.column_stack([np.ones(len(nb), dtype=np.float64), dx / sc])
        beta = np.linalg.solve(A.T @ A + reg, A.T @ R2[nb])
        res_abs[i] = float(np.mean(np.abs(R2[i] - beta[0])))

    sig = 1.4826 * np.median(res_abs[idxs], axis=1)
    med = max(float(np.median(sig)), 1e-6)
    sig_clamped = np.maximum(sig, floor_frac * med)

    p10, p90 = np.percentile(sig_clamped, [10.0, 90.0])
    p90_p10 = float(p90 / max(p10, 1e-12))
    var_r = max(float(np.mean(np.var(R2, axis=0))), 1e-12)
    nug_var_frac = float(np.median(sig_clamped**2) / var_r)

    A_g = np.column_stack([np.ones(N, dtype=np.float64), X])
    ls = np.log(sig_clamped)
    beta_g, _, _, _ = np.linalg.lstsq(A_g, ls, rcond=None)
    lin_r2 = 1.0 - float(np.var(ls - A_g @ beta_g) / max(float(np.var(ls)), 1e-12))
    diag = {"p90_p10": p90_p10, "nug_var_frac": nug_var_frac, "lin_r2": lin_r2}
    return sig_clamped[:, None], diag


def sample_spde_field(factor: SPDEFactor, n_channels: int = 1, seed: int = 0) -> np.ndarray:
    """Draw (N, n_channels) zero-mean unit-variance spatially correlated Gaussian field."""
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((factor.n_obs, n_channels))
    for _ in range(factor.smooth_steps):
        U = factor.lu.solve(U)
    U = U - np.mean(U, axis=0, keepdims=True)
    # Normalize each channel to exact unit variance to match target amplitude cleanly
    std = np.maximum(np.std(U, axis=0, keepdims=True), 1e-12)
    return U / std


@dataclass
class SPDEConditionalModel:
    """Pre-fitted smooth spline + sparse Matérn-SPDE conditional simulator."""

    mu_hat: np.ndarray        # (N, G)
    sigma_loc: np.ndarray     # (N, 1)
    L_gene: np.ndarray        # (G, G)
    factor: SPDEFactor
    nugget_frac: float        # fraction of residual variance treated as i.i.d. nugget
    corr_sd: float
    nugget_sd: float


@dataclass
class WildLocalBootModel:
    """Pre-fitted smooth spline + spatially correlated wild residual bootstrap."""

    mu_hat: np.ndarray        # (N, G)
    residuals: np.ndarray     # (N, G)
    factor: SPDEFactor


def _fit_smooth_mu(mesh: Mesh, X: np.ndarray, Y2: np.ndarray, degree: int = 1, lam_grad: float = 2e-2) -> np.ndarray:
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
    return mu_hat


def _estimate_nugget_fraction(X: np.ndarray, E: np.ndarray, k_nn: int = 4) -> float:
    """Estimate short-range i.i.d. nugget variance fraction from nearest-neighbor differences."""
    from scipy.spatial import cKDTree
    dists, idxs = cKDTree(X).query(X, k=min(k_nn + 1, len(X)))
    nb = idxs[:, 1]
    diff = E[:, 0] - E[nb, 0]
    var_nug = 0.5 * float(np.median(np.abs(diff)) / 0.67448975) ** 2
    var_tot = max(float(np.var(E[:, 0])), 1e-12)
    return float(np.clip(var_nug / var_tot, 0.0, 1.0))


def fit_spde_conditional(
    mesh: Mesh,
    X: np.ndarray,
    Y: np.ndarray,
    W: sp.csr_matrix,
    degree: int = 1,
    lam_grad: float = 2e-2,
    seed: int = 0,
) -> SPDEConditionalModel:
    """Fit smooth no-interface spline + sparse Matérn-SPDE heteroscedastic residual model."""
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    N, G = Y2.shape
    mu_hat = _fit_smooth_mu(mesh, X, Y2, degree=degree, lam_grad=lam_grad)
    R = Y2 - mu_hat

    sig = estimate_noise_local_heteroscedastic(X, R, k=min(25, N), floor_frac=0.25)[:, None]
    E = R / np.maximum(sig, 1e-6)
    E = E - np.mean(E, axis=0, keepdims=True)

    # Cross-gene covariance Cholesky
    cov_g = np.cov(E.T) if G > 1 else np.array([[float(np.var(E[:, 0]))]])
    if cov_g.ndim == 0:
        cov_g = cov_g.reshape(1, 1)
    eig_min = float(np.min(np.linalg.eigvalsh(cov_g)))
    if eig_min < 1e-6:
        cov_g = cov_g + (1e-6 - eig_min) * np.eye(G)
    L_gene = np.linalg.cholesky(cov_g)

    nug_frac = _estimate_nugget_fraction(X, E)
    mi_target = float(np.mean([_morans_i_fast(E[:, g], W) for g in range(G)]))
    # Match correlated component's Moran's I adjusted for nugget dilution
    mi_corr = float(np.clip(mi_target / max(1.0 - nug_frac, 0.15), 0.05, 0.96))
    factor = calibrate_spde_factor(W, target_moran_i=mi_corr, smooth_steps=2, seed=seed)

    return SPDEConditionalModel(
        mu_hat=mu_hat,
        sigma_loc=sig,
        L_gene=L_gene,
        factor=factor,
        nugget_frac=nug_frac,
        corr_sd=float(np.sqrt(max(1.0 - nug_frac, 0.0))),
        nugget_sd=float(np.sqrt(max(nug_frac, 0.0))),
    )


def generate_spde_conditional_surrogate(model: SPDEConditionalModel, seed: int = 0) -> np.ndarray:
    """Draw one sparse-SPDE conditional null realization."""
    rng = np.random.default_rng(seed)
    N, G = model.mu_hat.shape
    E_cor = sample_spde_field(model.factor, n_channels=G, seed=seed) if model.corr_sd > 1e-6 else 0.0
    E_nug = rng.standard_normal((N, G)) if model.nugget_sd > 1e-6 else 0.0
    E = model.corr_sd * E_cor + model.nugget_sd * E_nug
    return model.mu_hat + model.sigma_loc * (E @ model.L_gene.T)


def fit_wild_local_bootstrap(
    mesh: Mesh,
    X: np.ndarray,
    Y: np.ndarray,
    W: sp.csr_matrix,
    degree: int = 1,
    lam_grad: float = 2e-2,
    weight_moran_target: float = 0.80,
    seed: int = 0,
) -> WildLocalBootModel:
    """Fit smooth no-interface spline and cache smooth spatial wild-weight SPDE factor.

    Uses correlated smooth unit-variance wild weights w(X) so that `R_surr = w * R` preserves
    exact local heteroscedasticity |R_i|, cross-gene covariance, and local spatial smoothness
    while breaking global coherent step polarity.
    """
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    mu_hat = _fit_smooth_mu(mesh, X, Y2, degree=degree, lam_grad=lam_grad)
    R = Y2 - mu_hat
    # Match smooth weight spatial scale to moderate/high correlation (preserves smooth patches!)
    factor = calibrate_spde_factor(W, target_moran_i=weight_moran_target, smooth_steps=2, seed=seed)
    return WildLocalBootModel(mu_hat=mu_hat, residuals=R, factor=factor)


def generate_wild_local_surrogate(model: WildLocalBootModel, seed: int = 0) -> np.ndarray:
    """Draw one spatially correlated wild-bootstrap surrogate preserving local variance & cov."""
    w = sample_spde_field(model.factor, n_channels=1, seed=seed)  # (N, 1), shared across genes!
    return model.mu_hat + w * model.residuals

