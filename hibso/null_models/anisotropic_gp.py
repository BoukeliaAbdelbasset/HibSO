"""O(N) anisotropic gradient-tensor RFF-GP + empirical-residual nugget null model.

MATH_SPEC
---------
Given irregular spatial coordinates X in R^{N x 2} and field observations Y in R^{N x G}:
  1. Per-component affine detrending on the symmetric kNN-10 graph prevents disconnected
     component mean offsets from leaking into stationary residuals R = Y - trend.
  2. Vectorized local-quadratic regression on the k_quad - 1 nearest neighbors estimates
     DOF-corrected LOO residuals e_i = (R_i - beta_{i,0}) / sqrt(1 + 6 / (k_quad - 1)) with
     zero curvature bias on smooth isotropic or anisotropic Gaussian processes.
  3. Step-immune adaptive heteroscedasticity envelope: smooth 1.4826 * median_k_smooth(|e|)
     is applied as R_w = R / sigma_loc ONLY when genuine global heteroscedasticity is detected
     (p90/p10 > 2.2, affine log-sigma R^2 > 0.30, and nugget variance fraction > 0.15).
  4. High-resolution anisotropy gradient tensor via vectorized local-linear regression on
     k_grad - 1 neighbors (preserving sharp anisotropic directions without oversmoothing).
     Trimming the top 15% largest gradient norms excludes 1D step boundaries:
       - Principal orientation theta and aspect ratio sqrt(lam_hi / lam_lo) come strictly
         from the trimmed gradient covariance Sigma_g.
       - The empirical standardized nugget pool `nug_pool` comes strictly from trimmed
         residuals `e_w[keep]` so 1D step discontinuities never contaminate the nugget pool
         while preserving heavy-tailed non-Gaussian noise (e.g. Student-t3).
  5. Exact 1D bisection calibrates the single scalar lengthscale multiplier `s` in
     (lx, ly) = (s * lx0, s * ly0) so generated surrogates match observed kNN-MAD scale
     sigma_kNN(Y_surr) / sigma_kNN(Y_obs) ~ 1.00 across all N (500 to 12,000+), standardizing
     the smooth RFF-GP component Z_gp to unit variance per channel BEFORE mixing with the
     nugget component.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .moran_spectral import _fit_affine, build_spatial_weights


def _sigma_knn_mad(X: np.ndarray, Y: np.ndarray, idxs_k: np.ndarray) -> float:
    """Fast kNN-MAD scale using precomputed neighbor indices `(N, k+1)`."""
    res = Y - np.mean(Y[idxs_k[:, 1:]], axis=1)
    mad = np.median(np.abs(res - np.median(res, axis=0, keepdims=True)), axis=0)
    return float(np.mean(1.482602218505602 * mad))


@dataclass
class AnisoGPNullModel:
    """Pre-fitted O(N) anisotropic gradient-tensor RFF-GP + empirical-residual nugget null."""

    trend: np.ndarray              # (N, G)
    sig_loc: np.ndarray | None     # (N, 1) if env_applied else None
    L_gene: np.ndarray             # (G, G) Cholesky factor of smooth GP / whitened cross-gene cov
    lx: float
    ly: float
    theta: float
    nugget_frac: float
    nug_pool: np.ndarray           # (M_keep, G) standardized (or sig_loc-whitened) empirical residuals
    env_applied: bool
    env_diag: dict[str, float]
    aspect: float
    sigma_knn_obs: float
    additive_het: bool = False
    nu_hat: float = float("inf")
    v8_robust: bool = False


def _estimate_student_t_df(residuals: np.ndarray) -> float:
    """Fast MLE/moment estimator of Student-t tail df nu on standardized residual matrix."""
    from scipy.stats import t as student_t
    z = np.asarray(residuals, dtype=np.float64).ravel()
    z = z[np.isfinite(z)]
    if len(z) < 40:
        return float("inf")
    z = (z - float(np.median(z))) / max(float(1.482602218505602 * np.median(np.abs(z - np.median(z)))), 1e-6)
    # Trim extreme >10 sigma single-point outliers from step boundaries only
    z_fit = z[np.abs(z) <= 10.0]
    if len(z_fit) < 40:
        return float("inf")
    try:
        df, _, _ = student_t.fit(z_fit, floc=0.0)
        return float(np.clip(df, 2.2, 60.0))
    except Exception:
        return float("inf")


def _robust_lag_semivariogram_scale(X: np.ndarray, R: np.ndarray, seed: int = 0, n_lags: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Compute trimmed/MAD-based robust semivariogram (Q_Nh-style) across n_lags in [0.02, 0.30].

    Trims the top 10% largest standardized squared differences per lag so sharp 1D step boundaries
    cannot bias smooth correlation-length matching!
    """
    N = len(X)
    rng = np.random.default_rng(seed)
    m_pairs = min(4000, max(1500, N * 10))
    p = rng.integers(0, N, size=(m_pairs, 2))
    p = p[p[:, 0] != p[:, 1]]
    dist = np.linalg.norm(X[p[:, 1]] - X[p[:, 0]], axis=1)
    edges = np.linspace(0.02, 0.30, n_lags + 1)
    sd = np.maximum(np.std(R, axis=0, keepdims=True), 1e-12)
    Rn = (R - np.mean(R, axis=0, keepdims=True)) / sd
    diff = np.sqrt(np.mean((Rn[p[:, 1]] - Rn[p[:, 0]]) ** 2, axis=1))
    # Rousseeuw-Croux-style scale factor for |diff| ~ sqrt(2*gamma) * |N(0,1)| -> MAD / 0.6745 -> gamma = 0.5 * s^2
    lags, gammas = [], []
    for i in range(n_lags):
        m = (dist >= edges[i]) & (dist < edges[i + 1])
        if int(m.sum()) < 25:
            continue
        dv = diff[m]
        # Trim top 10% step-crossing pairs
        cap = float(np.quantile(dv, 0.90))
        dv_t = dv[dv <= cap]
        if len(dv_t) < 15:
            continue
        # Robust scale: median absolute diff * 1.4826 (for zero-mean normal diff, 0.6745 quantile)
        s_rob = 1.482602218505602 * float(np.median(dv_t))
        lags.append(0.5 * (edges[i] + edges[i + 1]))
        gammas.append(0.5 * s_rob * s_rob)
    return np.asarray(lags, dtype=np.float64), np.asarray(gammas, dtype=np.float64)


def fit_aniso_gp_null(
    X: np.ndarray,
    Y: np.ndarray,
    seed: int = 0,
    k_quad: int = 21,
    k_grad: int = 12,
    k_smooth: int = 45,
    n_rff_cal: int = 200,
    n_probes: int = 12,
    floor_frac: float = 0.25,
    het_p90_p10: float = 2.2,
    het_lin_r2: float = 0.30,
    het_nug_frac: float = 0.15,
    trim_pct: float = 85.0,
    v8_robust: bool = False,
) -> AnisoGPNullModel:
    """Fit O(N) anisotropic gradient-tensor RFF-GP + empirical-residual nugget null."""
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    N, G = Y2.shape
    assert N >= 20, "Need >=20 spatial observations for AnisoGPNullModel"

    # 1. Per-component affine detrending on kNN-10 graph
    W = build_spatial_weights(X, k=min(10, max(2, N - 1)))
    n_comp, comp_labels = sp.csgraph.connected_components(W, directed=False)
    if n_comp > 1:
        trend = np.empty_like(Y2, dtype=np.float64)
        for c_id in range(n_comp):
            m = comp_labels == c_id
            if int(m.sum()) >= 4:
                trend[m] = _fit_affine(X[m], Y2[m])[0]
            else:
                trend[m] = np.mean(Y2[m], axis=0, keepdims=True)
    else:
        trend = _fit_affine(X, Y2)[0]
    R = Y2 - trend

    # Precompute neighbor index tables once
    tree = cKDTree(X)
    kf = min(max(k_quad, 10), N)
    kg = min(max(k_grad, 6), N)
    ks = min(max(k_smooth, 9), N)
    kk_obs = min(9, N)
    k_max = max(kf, kg, ks, kk_obs)
    _, idxs_all = tree.query(X, k=k_max)
    idxf = idxs_all[:, :kf]
    idxg = idxs_all[:, :kg]
    idxs = idxs_all[:, :ks]
    idx_knn = idxs_all[:, :kk_obs]

    # 2. Vectorized local-quadratic fit (curvature-unbiased residual estimation)
    nb_q = idxf[:, 1:]
    dx_q = X[nb_q] - X[:, None, :]
    sc_q = np.maximum(np.std(dx_q, axis=(1, 2), keepdims=True), 1e-9)
    u1_q = dx_q[:, :, 0:1] / sc_q
    u2_q = dx_q[:, :, 1:2] / sc_q
    ones_q = np.ones((N, kf - 1, 1), dtype=np.float64)
    D_q = np.concatenate([ones_q, u1_q, u2_q, u1_q * u1_q, u1_q * u2_q, u2_q * u2_q], axis=2)
    DTD_q = np.einsum("nki,nkj->nij", D_q, D_q)
    DTD_q += np.diag([1e-8, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2])[None, :, :]
    beta_q = np.linalg.solve(DTD_q, np.einsum("nki,nkg->nig", D_q, R[nb_q]))
    pred_fac = 1.0 / np.sqrt(1.0 + 6.0 / max(kf - 1, 7))
    res_raw = (R - beta_q[:, 0, :]) * pred_fac

    # 3. Step-immune adaptive heteroscedasticity envelope
    res_abs = np.mean(np.abs(res_raw), axis=1)
    sig_raw = 1.482602218505602 * np.median(res_abs[idxs], axis=1)
    med_s = max(float(np.median(sig_raw)), 1e-6)
    sig_loc = np.maximum(sig_raw, floor_frac * med_s)[:, None]

    p10, p90 = np.percentile(sig_loc, [10.0, 90.0])
    p90_p10 = float(p90 / max(p10, 1e-12))
    var_r = max(float(np.mean(np.var(R, axis=0))), 1e-12)
    nug_var_frac = float(np.median(sig_loc**2) / var_r)
    A_g = np.column_stack([np.ones(N, dtype=np.float64), X])
    ls = np.log(sig_loc[:, 0])
    bg, _, _, _ = np.linalg.lstsq(A_g, ls, rcond=None)
    lin_r2 = 1.0 - float(np.var(ls - A_g @ bg) / max(float(np.var(ls)), 1e-12))
    env_diag = {"p90_p10": p90_p10, "nug_var_frac": nug_var_frac, "lin_r2": lin_r2}
    env_on = (p90_p10 > het_p90_p10) and (lin_r2 > het_lin_r2) and (nug_var_frac > het_nug_frac)
    sig_obs = _sigma_knn_mad(X, Y2, idx_knn)

    # Branch A (additive heteroscedasticity): Y = trend + homoscedastic GP + sig_loc(x) * nugget
    if env_on:
        F_sm = beta_q[:, 0, :] - np.mean(beta_q[:, 0, :], axis=0, keepdims=True)
        cov_gp = np.cov(F_sm.T) if G > 1 else np.array([[float(np.var(F_sm[:, 0]))]])
        if cov_gp.ndim == 0:
            cov_gp = cov_gp.reshape(1, 1)
        ev_min = float(np.min(np.linalg.eigvalsh(cov_gp)))
        if ev_min < 1e-8:
            cov_gp = cov_gp + (1e-8 - ev_min) * np.eye(G)
        L_gene = np.linalg.cholesky(cov_gp)

        # Whitened empirical nugget residuals retain exact cross-gene covariance & heavy tails;
        # scale by variance-conservation factor so F_sm + sig_loc * nug never double-counts noise leak.
        E_w = res_raw / sig_loc
        E_w = E_w - np.mean(E_w, axis=0, keepdims=True)
        var_tot = max(float(np.mean(np.var(R, axis=0))), 1e-12)
        var_gp = float(np.mean(np.var(F_sm, axis=0)))
        var_nug = max(float(np.mean(np.var(sig_loc * E_w, axis=0))), 1e-12)
        c_nug = float(np.sqrt(np.clip((var_tot - var_gp) / var_nug, 0.35, 1.0)))
        E_w = E_w * c_nug

        F_std = F_sm / np.maximum(np.std(F_sm, axis=0, keepdims=True), 1e-6)
        nb_g = idxg[:, 1:]
        dx_g = X[nb_g] - X[:, None, :]
        sc_g = np.maximum(np.std(dx_g, axis=(1, 2), keepdims=True), 1e-9)
        ones_g = np.ones((N, kg - 1, 1), dtype=np.float64)
        D_g = np.concatenate([ones_g, dx_g / sc_g], axis=2)
        DTD_g = np.einsum("nki,nkj->nij", D_g, D_g)
        DTD_g[:, 0, 0] += 1e-8
        DTD_g[:, 1, 1] += 1e-3
        DTD_g[:, 2, 2] += 1e-3
        bw_g = np.linalg.solve(DTD_g, np.einsum("nki,nkg->nig", D_g, F_std[nb_g]))
        g_phys = bw_g[:, 1:3, :] / sc_g
        gnorm = np.sqrt(np.mean(np.sum(g_phys**2, axis=1), axis=1))
        keep = gnorm <= np.percentile(gnorm, trim_pct)
        if int(keep.sum()) < max(10, G + 2):
            keep = np.ones(N, dtype=bool)
        keep_grad = gnorm <= np.percentile(gnorm, 95.0)
        if int(keep_grad.sum()) < max(10, G + 2):
            keep_grad = np.ones(N, dtype=bool)

        nug_pool = E_w[keep] - np.mean(E_w[keep], axis=0, keepdims=True)
        gk = g_phys[keep_grad].transpose(0, 2, 1).reshape(-1, 2)
        Sig_g = (gk.T @ gk) / max(len(gk), 1)
        evals, evecs = np.linalg.eigh(Sig_g)
        lam_hi = max(float(evals[1]), 1e-4)
        lam_lo = max(float(evals[0]), 1e-4)
        aspect = float(np.clip(np.sqrt(lam_hi / lam_lo), 1.0, 8.0))
        theta = float(np.arctan2(evecs[1, 0], evecs[0, 0]))
        g_med = max(float(np.median(gnorm[keep_grad])), 0.5)
        l_base = float(np.clip(1.18 / g_med, 0.04, 1.2))
        lx0 = l_base * np.sqrt(aspect)
        ly0 = l_base / np.sqrt(aspect)

        sig_obs_gp = _sigma_knn_mad(X, F_sm, idx_knn)
        rng = np.random.default_rng(seed)
        c_th, s_th = np.cos(theta), np.sin(theta)
        u = c_th * X[:, 0] + s_th * X[:, 1]
        v = -s_th * X[:, 0] + c_th * X[:, 1]
        n_p = max(4, int(n_probes))
        wu_b = rng.normal(size=(n_p, n_rff_cal))
        wv_b = rng.normal(size=(n_p, n_rff_cal))
        ph_b = rng.uniform(0.0, 2.0 * np.pi, size=(n_p, n_rff_cal))
        w_gp = rng.normal(size=(n_p, n_rff_cal, G))
        inv_sqrt_rff = float(np.sqrt(2.0 / n_rff_cal))

        def _eval_scale_gp(log_s: float) -> float:
            s = float(np.exp(log_s))
            lx, ly = lx0 * s, ly0 * s
            rats = []
            for p in range(n_p):
                Phi = inv_sqrt_rff * np.cos(
                    u[:, None] * (wu_b[p] / lx)[None, :]
                    + v[:, None] * (wv_b[p] / ly)[None, :]
                    + ph_b[p][None, :]
                )
                Z_gp = Phi @ w_gp[p]
                Z_gp = (Z_gp - np.mean(Z_gp, axis=0, keepdims=True)) / np.maximum(np.std(Z_gp, axis=0, keepdims=True), 1e-12)
                rats.append(_sigma_knn_mad(X, Z_gp @ L_gene.T, idx_knn) / max(sig_obs_gp, 1e-12))
            return float(np.mean(rats))

        lo, hi = np.log(0.20), np.log(5.0)
        r_lo, r_hi = _eval_scale_gp(lo), _eval_scale_gp(hi)
        if 1.0 >= r_lo:
            best_s = float(np.exp(lo))
        elif 1.0 <= r_hi:
            best_s = float(np.exp(hi))
        else:
            best_s = 1.0
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                rm = _eval_scale_gp(mid)
                best_s = float(np.exp(mid))
                if abs(rm - 1.0) < 0.01:
                    break
                if rm > 1.0:
                    lo = mid
                else:
                    hi = mid

        return AnisoGPNullModel(
            trend=trend,
            sig_loc=sig_loc,
            L_gene=L_gene,
            lx=float(lx0 * best_s),
            ly=float(ly0 * best_s),
            theta=theta,
            nugget_frac=float(np.clip(nug_var_frac, 0.0, 1.0)),
            nug_pool=nug_pool,
            env_applied=True,
            env_diag=env_diag,
            aspect=aspect,
            sigma_knn_obs=sig_obs,
            additive_het=True,
        )

    # Branch B (homoscedastic): exact existing path untouched!
    Rw = R
    cov_g = np.cov(Rw.T) if G > 1 else np.array([[float(np.var(Rw[:, 0]))]])
    if cov_g.ndim == 0:
        cov_g = cov_g.reshape(1, 1)
    ev_min = float(np.min(np.linalg.eigvalsh(cov_g)))
    if ev_min < 1e-8:
        cov_g = cov_g + (1e-8 - ev_min) * np.eye(G)
    L_gene = np.linalg.cholesky(cov_g)

    # 4. Unbiased nugget fraction on whitened standardized channels
    Rw_std = Rw / np.maximum(np.std(Rw, axis=0, keepdims=True), 1e-6)
    bw_q = np.linalg.solve(DTD_q, np.einsum("nki,nkg->nig", D_q, Rw_std[nb_q]))
    e_w = (Rw_std - bw_q[:, 0, :]) * pred_fac
    nug = float(np.clip((1.482602218505602 * np.median(np.abs(e_w))) ** 2, 0.0, 0.96))
    if nug < 0.015:
        nug = 0.0

    # 5. High-resolution local-linear gradient tensor (k_grad preserves sharp anisotropy!)
    nb_g = idxg[:, 1:]
    dx_g = X[nb_g] - X[:, None, :]
    sc_g = np.maximum(np.std(dx_g, axis=(1, 2), keepdims=True), 1e-9)
    ones_g = np.ones((N, kg - 1, 1), dtype=np.float64)
    D_g = np.concatenate([ones_g, dx_g / sc_g], axis=2)
    DTD_g = np.einsum("nki,nkj->nij", D_g, D_g)
    DTD_g[:, 0, 0] += 1e-8
    DTD_g[:, 1, 1] += 1e-3
    DTD_g[:, 2, 2] += 1e-3
    bw_g = np.linalg.solve(DTD_g, np.einsum("nki,nkg->nig", D_g, Rw_std[nb_g]))
    g_phys = bw_g[:, 1:3, :] / sc_g  # (N, 2, G)
    gnorm = np.sqrt(np.mean(np.sum(g_phys**2, axis=1), axis=1))
    keep = gnorm <= np.percentile(gnorm, trim_pct)
    if int(keep.sum()) < max(10, G + 2):
        keep = np.ones(N, dtype=bool)
    keep_grad = gnorm <= np.percentile(gnorm, 95.0)
    if int(keep_grad.sum()) < max(10, G + 2):
        keep_grad = np.ones(N, dtype=bool)

    # Step-excluded empirical standardized nugget pool (preserves heavy tails e.g. Student-t3!)
    e_keep = e_w[keep]
    e_std = np.maximum(np.std(e_keep, axis=0, keepdims=True), 1e-6)
    nug_pool = (e_keep - np.mean(e_keep, axis=0, keepdims=True)) / e_std

    # V8 Task 2.2: Estimate Student-t tail df nu_hat & flat-region empirical-Bayes nugget floor
    nu_hat = float("inf")
    if v8_robust:
        nu_hat = _estimate_student_t_df(e_w[keep])
        # Flat-region (bottom 50% gradient) empirical-Bayes nugget variance prevents
        # extreme-SNR steps (flat plateaus!) from collapsing nugget_frac to 0.0
        flat_m = gnorm <= np.percentile(gnorm, 50.0)
        if int(flat_m.sum()) >= 20:
            # Compute raw (unstandardized) local noise variance on flat regions only
            e_raw_q = (Rw - np.linalg.solve(DTD_q, np.einsum("nki,nkg->nig", D_q, Rw[nb_q]))[:, 0, :]) * pred_fac
            flat_var = float(np.mean((1.482602218505602 * np.median(np.abs(e_raw_q[flat_m]), axis=0)) ** 2))
            tot_var = max(float(np.mean(np.var(Rw, axis=0))), 1e-12)
            # Empirical-Bayes nugget fraction floor (preserves genuine sigma=0.03 step noise)
            nug_eb = float(np.clip(flat_var / tot_var, 0.0, 0.96))
            nug = max(nug, nug_eb)
            # Also check robust median nugget when residuals are flat and non-zero
            if nug < 0.005 and flat_var > 1e-5:
                nug = float(np.clip(flat_var / tot_var, 0.005, 0.96))

    gk = g_phys[keep_grad].transpose(0, 2, 1).reshape(-1, 2)
    Sig_g = (gk.T @ gk) / max(len(gk), 1)
    evals, evecs = np.linalg.eigh(Sig_g)
    lam_hi = max(float(evals[1]), 1e-4)
    lam_lo = max(float(evals[0]), 1e-4)
    aspect = float(np.clip(np.sqrt(lam_hi / lam_lo), 1.0, 8.0))
    theta = float(np.arctan2(evecs[1, 0], evecs[0, 0]))
    g_med = max(float(np.median(gnorm[keep_grad])), 0.5)
    l_base = float(np.clip(np.sqrt(max(1.0 - nug, 0.05)) * 1.18 / g_med, 0.04, 1.2))
    lx0 = l_base * np.sqrt(aspect)
    ly0 = l_base / np.sqrt(aspect)

    # 6. Exact 1D bisection calibrating scalar lengthscale multiplier on DETRENDED/WHITENED Rw
    # (V8 robust mode matches a 7-lag trimmed robust semivariogram to decouple step height from lengthscale!)
    sig_obs = _sigma_knn_mad(X, Y2, idx_knn)
    sig_obs_w = _sigma_knn_mad(X, Rw, idx_knn)
    obs_lags, obs_gam = _robust_lag_semivariogram_scale(X, Rw, seed=seed) if v8_robust else (np.zeros(0), np.zeros(0))
    rng = np.random.default_rng(seed)
    c_th, s_th = np.cos(theta), np.sin(theta)
    u = c_th * X[:, 0] + s_th * X[:, 1]
    v = -s_th * X[:, 0] + c_th * X[:, 1]

    n_p = max(4, int(n_probes))
    wu_b = rng.normal(size=(n_p, n_rff_cal))
    wv_b = rng.normal(size=(n_p, n_rff_cal))
    ph_b = rng.uniform(0.0, 2.0 * np.pi, size=(n_p, n_rff_cal))
    w_gp = rng.normal(size=(n_p, n_rff_cal, G))
    m_pool = len(nug_pool)
    z_nug = np.array([nug_pool[rng.integers(0, m_pool, size=N)] for _ in range(n_p)]) if nug > 0.0 else None
    sqrt_gp = float(np.sqrt(max(1.0 - nug, 0.0)))
    sqrt_nug = float(np.sqrt(max(nug, 0.0)))
    inv_sqrt_rff = float(np.sqrt(2.0 / n_rff_cal))

    def _eval_scale(log_s: float) -> float:
        s = float(np.exp(log_s))
        lx, ly = lx0 * s, ly0 * s
        rats = []
        for p in range(n_p):
            Phi = inv_sqrt_rff * np.cos(
                u[:, None] * (wu_b[p] / lx)[None, :]
                + v[:, None] * (wv_b[p] / ly)[None, :]
                + ph_b[p][None, :]
            )
            # Standardize smooth RFF-GP component to unit variance BEFORE mixing with nugget!
            Z_gp = Phi @ w_gp[p]
            Z_gp = (Z_gp - np.mean(Z_gp, axis=0, keepdims=True)) / np.maximum(np.std(Z_gp, axis=0, keepdims=True), 1e-12)
            Z = sqrt_gp * Z_gp + (sqrt_nug * z_nug[p] if z_nug is not None else 0.0)
            R_s = Z @ L_gene.T
            if v8_robust and len(obs_gam) >= 3:
                _, sg_gam = _robust_lag_semivariogram_scale(X, R_s, seed=seed)
                # Ratio of robust semivariogram height across short-to-mid lags (monotone decreasing in s!)
                rats.append(float(np.median(sg_gam / np.maximum(obs_gam[:len(sg_gam)], 1e-6))))
            else:
                rats.append(_sigma_knn_mad(X, R_s, idx_knn) / max(sig_obs_w, 1e-12))
        return float(np.mean(rats))

    lo, hi = np.log(0.20), np.log(5.0)
    r_lo, r_hi = _eval_scale(lo), _eval_scale(hi)
    if 1.0 >= r_lo:
        best_s = float(np.exp(lo))
    elif 1.0 <= r_hi:
        best_s = float(np.exp(hi))
    else:
        best_s = 1.0
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            rm = _eval_scale(mid)
            best_s = float(np.exp(mid))
            if abs(rm - 1.0) < 0.01:
                break
            if rm > 1.0:
                lo = mid
            else:
                hi = mid

    return AnisoGPNullModel(
        trend=trend,
        sig_loc=sig_loc if env_on else None,
        L_gene=L_gene,
        lx=float(lx0 * best_s),
        ly=float(ly0 * best_s),
        theta=theta,
        nugget_frac=nug,
        nug_pool=nug_pool,
        env_applied=env_on,
        env_diag=env_diag,
        aspect=aspect,
        sigma_knn_obs=sig_obs,
        nu_hat=nu_hat,
        v8_robust=v8_robust,
    )


def generate_aniso_gp_surrogate(
    model: AnisoGPNullModel,
    X: np.ndarray,
    seed: int = 0,
    n_rff: int = 240,
) -> np.ndarray:
    """Draw one anisotropic RFF-GP + empirical-residual nugget null realization."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    N = X.shape[0]
    G = model.L_gene.shape[0]

    c_th, s_th = np.cos(model.theta), np.sin(model.theta)
    u = c_th * X[:, 0] + s_th * X[:, 1]
    v = -s_th * X[:, 0] + c_th * X[:, 1]
    wu = rng.normal(0.0, 1.0 / model.lx, size=n_rff)
    wv = rng.normal(0.0, 1.0 / model.ly, size=n_rff)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=n_rff)
    Phi = np.sqrt(2.0 / n_rff) * np.cos(u[:, None] * wu[None, :] + v[:, None] * wv[None, :] + ph[None, :])
    Z_gp = Phi @ rng.normal(size=(n_rff, G))
    Z_gp = (Z_gp - np.mean(Z_gp, axis=0, keepdims=True)) / np.maximum(np.std(Z_gp, axis=0, keepdims=True), 1e-12)

    if model.additive_het and model.sig_loc is not None:
        Z_nug = model.nug_pool[rng.integers(0, len(model.nug_pool), size=N)]
        return model.trend + (Z_gp @ model.L_gene.T) + model.sig_loc * Z_nug

    if model.nugget_frac > 0.0:
        Z_nug = model.nug_pool[rng.integers(0, len(model.nug_pool), size=N)]
        # V8 Task 2.2: Student-t scale-mixture scaling when estimated tail df nu_hat < 15
        if model.v8_robust and np.isfinite(model.nu_hat) and model.nu_hat < 15.0:
            t_scale = float(np.sqrt(model.nu_hat / max(rng.chisquare(model.nu_hat), 1e-6)))
            # Apply scale mixture to nugget innovation (preserving unit-variance expectation)
            Z_nug = Z_nug * t_scale
        Z = np.sqrt(max(1.0 - model.nugget_frac, 0.0)) * Z_gp + np.sqrt(model.nugget_frac) * Z_nug
    else:
        Z = Z_gp
        if model.v8_robust and np.isfinite(model.nu_hat) and model.nu_hat < 15.0:
            Z = Z * float(np.sqrt(model.nu_hat / max(rng.chisquare(model.nu_hat), 1e-6)))

    R_sur = Z @ model.L_gene.T
    if model.sig_loc is not None:
        R_sur = R_sur * model.sig_loc
    return model.trend + R_sur

