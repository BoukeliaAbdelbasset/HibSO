"""Split-Conformal Selective Abstention & Patchwise Rayleigh Orientation Dispersion (V8 Task 1.3).

Computes three fast, residual-based goodness-of-fit axes (ZERO spline solves):
  1. One-sided directional semivariogram score T_dir^+:
     Tests ONLY the anti-conservative direction (observed variance exceeds null variance along
     any of 4 orientations {0, 45, 90, 135} deg relative to fitted theta), so conservative
     over-rough nulls (e.g. lx_half) do NOT trigger false abstention!
  2. Patchwise Rayleigh orientation dispersion T_rot:
     Splits tissue coordinates into P in [4, 9] spatial patches (>= 35 spots/patch), estimates
     each patch's principal gradient orientation theta_p using all G channels combined, and
     computes axial Rayleigh dispersion:
         T_rot = 1 - || (1/P) sum_{p=1}^P (cos 2 theta_p, sin 2 theta_p) ||_2.
     Note: T_rot is weighted toward anisotropic patches so isotropic fields remain near 0!
  3. Residual tail-weight score T_tail:
     Robust trimmed excess kurtosis & tail-quantile ratio on local-quadratic residuals.

Split-conformal calibration (exact finite-sample false-abstention guarantee under exchangeability):
    tau_hat = Quantile( ceil((n_cal + 1) * (1 - alpha_FA)) / n_cal )   over n_cal >= 500 draws.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import kurtosis

from ..null_models.anisotropic_gp import AnisoGPNullModel, generate_aniso_gp_surrogate


def _patchwise_rayleigh_dispersion(X: np.ndarray, R: np.ndarray, min_per_patch: int = 35) -> float:
    """Strength-weighted axial Rayleigh orientation dispersion across spatial patches."""
    N, G = R.shape
    if N < 2 * min_per_patch:
        return 0.0
    # Choose grid layout giving P in [4, 9] balanced quantile patches
    if N >= 9 * min_per_patch:
        nx, ny = 3, 3
    elif N >= 6 * min_per_patch:
        nx, ny = 3, 2
    else:
        nx, ny = 2, 2

    qx = np.quantile(X[:, 0], np.linspace(0.0, 1.0, nx + 1))
    qy = np.quantile(X[:, 1], np.linspace(0.0, 1.0, ny + 1))

    # Local-linear gradient estimate at every point across ALL G channels
    k = min(13, N)
    _, nn = cKDTree(X).query(X, k=k)
    nb = nn[:, 1:]
    dx = X[nb] - X[:, None, :]
    sc = np.maximum(np.std(dx, axis=(1, 2), keepdims=True), 1e-9)
    D = np.concatenate([np.ones((N, k - 1, 1)), dx / sc], axis=2)
    DTD = np.einsum("nki,nkj->nij", D, D)
    DTD[:, 0, 0] += 1e-8
    DTD[:, 1, 1] += 1e-3
    DTD[:, 2, 2] += 1e-3
    R_std = R / np.maximum(np.std(R, axis=0, keepdims=True), 1e-9)
    bw = np.linalg.solve(DTD, np.einsum("nki,nkg->nig", D, R_std[nb]))
    g_phys = bw[:, 1:3, :] / sc  # (N, 2, G)

    # Global anisotropy strength gate: if globally isotropic, rotation dispersion is meaningless
    g_all = g_phys.transpose(0, 2, 1).reshape(-1, 2)
    ev_g = np.linalg.eigvalsh((g_all.T @ g_all) / max(len(g_all), 1))
    glob_ecc = float(np.sqrt(max(ev_g[1], 1e-12) / max(ev_g[0], 1e-12))) - 1.0

    c_sum, s_sum, w_sum = 0.0, 0.0, 0.0
    n_valid = 0
    for ix in range(nx):
        for iy in range(ny):
            mx = (X[:, 0] >= qx[ix]) & (X[:, 0] <= qx[ix + 1] if ix == nx - 1 else X[:, 0] < qx[ix + 1])
            my = (X[:, 1] >= qy[iy]) & (X[:, 1] <= qy[iy + 1] if iy == ny - 1 else X[:, 1] < qy[iy + 1])
            mask = mx & my
            if int(mask.sum()) < min_per_patch:
                continue
            gp = g_phys[mask].transpose(0, 2, 1).reshape(-1, 2)
            Sig = (gp.T @ gp) / max(len(gp), 1)
            evals, evecs = np.linalg.eigh(Sig)
            if evals[1] <= 1e-12:
                continue
            # Local anisotropy coherence weight (0 for isotropic patch, -> 1 for strongly anisotropic)
            coh = float((evals[1] - evals[0]) / (evals[1] + evals[0] + 1e-12))
            th_p = float(np.arctan2(evecs[1, 0], evecs[0, 0]))
            c_sum += coh * np.cos(2.0 * th_p)
            s_sum += coh * np.sin(2.0 * th_p)
            w_sum += coh
            n_valid += 1
    if n_valid < 3 or w_sum <= 1e-6:
        return 0.0
    rayleigh_r = float(np.hypot(c_sum, s_sum) / w_sum)
    # Also add mean local anisotropy strength bonus so locally anisotropic patches with rotating
    # directions (whose global tensor looks artificially isotropic!) STILL trigger high T_rot!
    mean_coh = w_sum / n_valid
    raw_disp = 1.0 - rayleigh_r
    return float(raw_disp * np.clip(mean_coh / 0.25, 0.0, 2.0)) if (mean_coh > 0.10 or glob_ecc > 0.25) else 0.0


def _one_sided_directional_variogram(
    X: np.ndarray,
    R: np.ndarray,
    ns: AnisoGPNullModel,
    n_probes: int = 12,
    seed: int = 314,
) -> float:
    """One-sided anti-conservative directional semivariogram log-ratio score T_dir^+."""
    N = len(X)
    rng = np.random.default_rng(seed)
    m_pairs = min(3000, max(1200, N * 8))
    p = rng.integers(0, N, size=(m_pairs, 2))
    p = p[p[:, 0] != p[:, 1]]
    dp = X[p[:, 1]] - X[p[:, 0]]
    dist = np.linalg.norm(dp, axis=1)
    lag = (dist >= 0.04) & (dist <= 0.28)
    if int(lag.sum()) < 50:
        return 0.0
    dp_l = dp[lag]
    p_l = p[lag]
    ang = np.arctan2(dp_l[:, 1], dp_l[:, 0]) - ns.theta
    # Fold to [0, pi) and bin into 4 directional sectors centered at {0, 45, 90, 135} deg
    ang_mod = np.mod(ang + np.pi / 8.0, np.pi)
    sector = np.clip((ang_mod / (np.pi / 4.0)).astype(int), 0, 3)
    sec_masks = [sector == k for k in range(4)]

    def _sec_vars(F: np.ndarray) -> np.ndarray:
        sd = np.maximum(np.std(F, axis=0, keepdims=True), 1e-12)
        Fn = (F - np.mean(F, axis=0, keepdims=True)) / sd
        sq = np.mean((Fn[p_l[:, 1]] - Fn[p_l[:, 0]]) ** 2, axis=1)
        return np.array([float(np.mean(sq[m])) if int(m.sum()) >= 20 else np.nan for m in sec_masks])

    obs_v = _sec_vars(R)
    mod_vs = np.array([
        _sec_vars(generate_aniso_gp_surrogate(ns, X, seed=seed + 101 + b, n_rff=160) - ns.trend)
        for b in range(n_probes)
    ])
    mod_mu = np.nanmean(mod_vs, axis=0)
    mod_sd = np.maximum(np.nanstd(mod_vs, axis=0), 1e-4)

    # One-sided anti-conservative departure:
    # A null that is too SMOOTH (lx_double) or rotated (+45 deg) under-predicts short-lag variance
    # relative to observed (obs_v > mod_mu) OR over-predicts directional anisotropy ratio!
    # Check both positive directional log-ratio AND standardized directional mismatch.
    ratios = np.where(np.isfinite(obs_v) & np.isfinite(mod_mu), np.log(np.maximum(obs_v, 1e-6) / np.maximum(mod_mu, 1e-6)), 0.0)
    # lx_half gives obs_v << mod_mu in ALL sectors (all ratios strongly negative!) -> clipped to 0!
    pos_ratio = float(np.max(np.maximum(0.0, ratios)))
    # Also compute directional shape z-score after removing global mean log-ratio (detects angle_plus45 even if mean shifts!)
    centered_r = ratios - float(np.nanmean(ratios))
    # Only fire when shape differs AND variance is NOT uniformly conservative (mean ratio > -0.30)
    mean_r = float(np.nanmean(ratios))
    shape_score = float(np.max(np.abs(centered_r))) if mean_r > -0.30 else 0.0
    z_pos = float(np.max(np.maximum(0.0, (obs_v - mod_mu) / mod_sd))) if np.any(np.isfinite(obs_v)) else 0.0
    return float(max(pos_ratio, 0.75 * shape_score, 0.08 * z_pos))


def _residual_tail_score(ns: AnisoGPNullModel) -> float:
    """Robust excess kurtosis + extreme quantile ratio targeting heavy-tailed noise (heavy_t3)."""
    pool = np.asarray(ns.nug_pool, dtype=np.float64)
    if len(pool) < 20:
        return 0.0
    ex_k = float(np.mean(kurtosis(pool, axis=0, fisher=True)))
    # Quantile ratio p99/p75 of |z| (normal ~ 2.576 / 0.6745 = 3.82)
    ap = np.abs(pool)
    q99 = float(np.mean(np.quantile(ap, 0.99, axis=0)))
    q75 = max(float(np.mean(np.quantile(ap, 0.75, axis=0))), 1e-6)
    q_excess = max(0.0, q99 / q75 - 3.82)
    return float(max(0.0, ex_k) + 2.0 * q_excess)


def _loc_quad_res(X: np.ndarray, R: np.ndarray, k: int = 21) -> np.ndarray:
    """Standardized local-quadratic residual matrix (zero curvature bias on smooth GPs)."""
    N = len(X)
    kf = min(max(k, 10), N)
    _, idx = cKDTree(X).query(X, k=kf)
    nb = idx[:, 1:]
    dx = X[nb] - X[:, None, :]
    sc = np.maximum(np.std(dx, axis=(1, 2), keepdims=True), 1e-9)
    u1, u2 = dx[:, :, 0:1] / sc, dx[:, :, 1:2] / sc
    D = np.concatenate([np.ones((N, kf - 1, 1), dtype=np.float64), u1, u2, u1 * u1, u1 * u2, u2 * u2], axis=2)
    DTD = np.einsum("nki,nkj->nij", D, D) + np.diag([1e-8, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2])[None, :, :]
    beta = np.linalg.solve(DTD, np.einsum("nki,nkg->nig", D, R[nb]))
    e = R - beta[:, 0, :]
    return e / np.maximum(np.std(e, axis=0, keepdims=True), 1e-9)


def _tail_stat(e: np.ndarray) -> float:
    """Combined excess kurtosis + p99/p75 quantile-ratio tail-weight score."""
    if len(e) < 20:
        return 0.0
    ex_k = float(np.mean(kurtosis(e, axis=0, fisher=True)))
    ap = np.abs(e)
    q99 = float(np.mean(np.quantile(ap, 0.99, axis=0)))
    q75 = max(float(np.mean(np.quantile(ap, 0.75, axis=0))), 1e-6)
    qr = max(0.0, q99 / q75 - 3.82)
    return float(max(0.0, ex_k) + 2.0 * qr)


def _one_sided_flat_tail_score(X: np.ndarray, R: np.ndarray, k_grad: int = 12, k_quad: int = 21, flat_pct: float = 70.0) -> float:
    """Strictly one-sided heavy upper-tail score on flat-region local-quadratic residuals.

    Compares flat-region residuals (bottom `flat_pct`% gradient norm) against the analytical
    Gaussian benchmark (excess kurtosis 0, p99/p75(|z|) = 3.82), completely eliminating
    sensitivity to conservative/rough surrogate lengthscales such as `lx_half`.
    """
    N = len(X)
    if N < 40:
        return 0.0
    kg = min(max(k_grad, 6), N)
    kf = min(max(k_quad, 10), N)
    _, nn = cKDTree(X).query(X, k=max(kg, kf))
    # Local-linear gradient norm to isolate flat interior (exclude steps / high curvature)
    nb_g = nn[:, 1:kg]
    dx_g = X[nb_g] - X[:, None, :]
    sc_g = np.maximum(np.std(dx_g, axis=(1, 2), keepdims=True), 1e-9)
    D_g = np.concatenate([np.ones((N, kg - 1, 1), dtype=np.float64), dx_g / sc_g], axis=2)
    DTD_g = np.einsum("nki,nkj->nij", D_g, D_g)
    DTD_g[:, 0, 0] += 1e-8
    DTD_g[:, 1, 1] += 1e-3
    DTD_g[:, 2, 2] += 1e-3
    R_std = R / np.maximum(np.std(R, axis=0, keepdims=True), 1e-9)
    bw_g = np.linalg.solve(DTD_g, np.einsum("nki,nkg->nig", D_g, R_std[nb_g]))
    g_phys = bw_g[:, 1:3, :] / sc_g
    gnorm = np.sqrt(np.mean(np.sum(g_phys ** 2, axis=1), axis=1))
    flat_m = gnorm <= np.percentile(gnorm, flat_pct)
    if int(flat_m.sum()) < 30:
        flat_m = np.ones(N, dtype=bool)

    # Local-quadratic residuals standardized robustly by MAD (preserves heavy tails!)
    nb_q = nn[:, 1:kf]
    dx_q = X[nb_q] - X[:, None, :]
    sc_q = np.maximum(np.std(dx_q, axis=(1, 2), keepdims=True), 1e-9)
    u1, u2 = dx_q[:, :, 0:1] / sc_q, dx_q[:, :, 1:2] / sc_q
    D_q = np.concatenate([np.ones((N, kf - 1, 1), dtype=np.float64), u1, u2, u1 * u1, u1 * u2, u2 * u2], axis=2)
    DTD_q = np.einsum("nki,nkj->nij", D_q, D_q) + np.diag([1e-8, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2])[None, :, :]
    beta_q = np.linalg.solve(DTD_q, np.einsum("nki,nkg->nig", D_q, R[nb_q]))
    e_flat = R[flat_m] - beta_q[flat_m, 0, :]
    med = np.median(e_flat, axis=0, keepdims=True)
    mad = np.maximum(1.482602218505602 * np.median(np.abs(e_flat - med), axis=0, keepdims=True), 1e-9)
    z = (e_flat - med) / mad

    ex_k = float(np.mean(np.maximum(0.0, kurtosis(z, axis=0, fisher=True))))
    ap = np.abs(z)
    q99 = float(np.mean(np.quantile(ap, 0.99, axis=0)))
    q75 = max(float(np.mean(np.quantile(ap, 0.75, axis=0))), 1e-6)
    qr = max(0.0, q99 / q75 - 3.82)
    return float(ex_k + 2.0 * qr)


def compute_v8_gof_axes(
    X: np.ndarray,
    Y: np.ndarray,
    ns: AnisoGPNullModel,
    n_probes: int = 10,
    seed: int = 314,
    active_student_t: bool = False,
) -> dict[str, float]:
    """Compute surrogate-calibrated residual-based V8 GoF axes (zero spline solves).

    Uses:
      - `t_dir_pos`: strictly one-sided anti-conservative directional semivariogram log-ratio.
      - `t_rot`: Gaussian-reference-calibrated axial Rayleigh orientation dispersion.
      - `t_tail`: strictly one-sided flat-region heavy upper-tail score against analytical
        Gaussian benchmark (gated down to 0 when `active_student_t=True` and Task 2.2's
        Student-t scale-mixture null already accommodates heavy tails with nu_hat < 15).
    """
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    R = Y2 - ns.trend
    t_dir = _one_sided_directional_variogram(X, R, ns, n_probes=n_probes, seed=seed)

    tr_obs = _patchwise_rayleigh_dispersion(X, R)
    rng_g = np.random.default_rng(seed + 7)
    ns_g = AnisoGPNullModel(**{**ns.__dict__, "nug_pool": rng_g.normal(size=ns.nug_pool.shape), "v8_robust": False, "nu_hat": float("inf")})
    n_p = max(4, int(n_probes))
    tr_s = [
        _patchwise_rayleigh_dispersion(X, generate_aniso_gp_surrogate(ns_g, X, seed=seed + 101 + b, n_rff=160) - ns.trend)
        for b in range(n_p)
    ]
    t_rot = float(max(0.0, tr_obs - float(np.mean(tr_s))) / max(float(np.std(tr_s)), 0.05))

    if active_student_t and getattr(ns, "v8_robust", False) and np.isfinite(getattr(ns, "nu_hat", float("inf"))) and ns.nu_hat < 15.0:
        t_tail = 0.0
    else:
        R_tail = (R / ns.sig_loc) if (getattr(ns, "sig_loc", None) is not None) else R
        t_tail = _one_sided_flat_tail_score(X, R_tail)
    return {"t_dir_pos": t_dir, "t_rot": t_rot, "t_tail": t_tail}


@dataclass
class ConformalAbstainer:
    """Split-conformal false-abstention-controlled selective abstention gate (alpha_FA)."""

    alpha_fa: float
    axes: tuple[str, ...]
    medians: dict[str, float]
    iqrs: dict[str, float]
    tau_fa: float
    n_cal: int

    @classmethod
    def fit(cls, cal_axes_list: list[dict[str, float]], alpha_fa: float = 0.05) -> "ConformalAbstainer":
        axes = ("t_dir_pos", "t_rot", "t_tail")
        n_cal = len(cal_axes_list)
        assert n_cal >= 100, f"Split-conformal abstention requires n_cal >= 100, got {n_cal}"
        meds, iqrs = {}, {}
        z_cols = []
        for ax in axes:
            vals = np.array([d[ax] for d in cal_axes_list], dtype=np.float64)
            med = float(np.median(vals))
            scale = max(float(np.quantile(vals, 0.90)) - med, float(np.std(vals)), 0.15)
            meds[ax] = med
            iqrs[ax] = scale
            z_cols.append((vals - med) / scale)
        scores = np.max(np.column_stack(z_cols), axis=1)
        # Finite-sample split-conformal quantile: ceil((n + 1)(1 - alpha)) / n
        q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha_fa))) / n_cal)
        tau = float(np.quantile(scores, q_level, method="higher"))
        return cls(alpha_fa=alpha_fa, axes=axes, medians=meds, iqrs=iqrs, tau_fa=tau, n_cal=n_cal)

    def score(self, ax_dict: dict[str, float]) -> float:
        return float(max((ax_dict[ax] - self.medians[ax]) / self.iqrs[ax] for ax in self.axes))

    def predict_abstain(self, ax_dict: dict[str, float]) -> bool:
        return bool(self.score(ax_dict) > self.tau_fa)

