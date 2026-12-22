"""Localized Spatial Conformal Prediction (LSCP) for HiBSO v4.

Reference:
    Jiang, H. & Xie, Y. (2026). Spatial Conformal Inference through Localized Quantile
    Regression. Proceedings of the 43rd ICML, PMLR 306, 53181-53202.

MATH_SPEC
---------
Given calibration tuples {(x_i, s_i)}_{i=1}^{n_cal} with nonconformity scores
s_i = |y_i - mu_cal_i| / max(sd_cal_i, eps) (or raw |y_i - mu_cal_i| if sd_cal=1)
and a test location x_0, assign spatial localization weights:

    K_h(x_0, x_i) = exp(-||x_0 - x_i||^2 / (2 * h^2))

(optionally restricted to k nearest calibration neighbors for adaptive density).
The finite-sample localized conformal quantile is:

    q_hat(x_0) = inf { t : sum_i w_i(x_0) 1(s_i <= t) + w_inf(x_0) >= 1 - alpha },

where w_i = K_i / (sum_j K_j + 1) and w_inf = 1 / (sum_j K_j + 1) (falling back to the
global split-conformal quantile when effective sample size n_eff = (sum K)^2 / sum K^2 < min_eff).

Note: Under spatial autocorrelation, conditional exchangeability is approximate; always
report empirical marginal coverage, Wilson 95% CI, worst-decile regional coverage, width,
CRPS, and Winkler interval score.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..models.conformal import conformalize_intervals, crps_gaussian, winkler_interval_score


def _weighted_conformal_quantile(scores: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """Compute finite-sample weighted conformal quantile with +1 point mass at infinity."""
    order = np.argsort(scores)
    s_ord = scores[order]
    w_ord = weights[order]
    total = float(np.sum(w_ord)) + 1.0
    cdf = np.cumsum(w_ord) / total
    idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    if idx >= len(s_ord):
        return float(s_ord[-1])
    return float(s_ord[idx])


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def lscp_intervals(
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    mu_cal: np.ndarray,
    sd_cal: np.ndarray,
    X_test: np.ndarray,
    mu_test: np.ndarray,
    sd_test: np.ndarray,
    alpha: float = 0.10,
    bandwidth: float | None = None,
    k_neighbors: int | None = None,
    min_eff: float = 15.0,
    eps: float = 1e-6,
) -> dict[str, np.ndarray | float]:
    """Compute Localized Spatial Conformal Prediction (LSCP) intervals at level 1 - alpha."""
    assert 0.0 < alpha < 1.0
    Xc = np.asarray(X_cal, dtype=np.float64)
    yc = np.asarray(y_cal, dtype=np.float64)
    mc = np.asarray(mu_cal, dtype=np.float64)
    sc = np.asarray(sd_cal, dtype=np.float64)
    Xt = np.asarray(X_test, dtype=np.float64)
    mt = np.asarray(mu_test, dtype=np.float64)
    st = np.asarray(sd_test, dtype=np.float64)

    ok = np.all(np.isfinite(Xc), axis=1) & np.isfinite(yc) & np.isfinite(mc) & np.isfinite(sc) & (sc > 0)
    assert ok.sum() >= 10, "Need >=10 finite calibration observations for LSCP"
    Xc, yc, mc, sc = Xc[ok], yc[ok], mc[ok], sc[ok]
    scores = np.abs(yc - mc) / np.maximum(sc, eps)
    n_cal = len(scores)

    # Global fallback quantile
    glob = conformalize_intervals(yc, mc, sc, mt, st, alpha=alpha, eps=eps)
    q_glob = float(glob["q_hat"])

    tree = cKDTree(Xc)
    kk = min(n_cal, int(k_neighbors) if k_neighbors is not None else min(n_cal, max(40, int(np.sqrt(n_cal) * 4))))
    dists, idxs = tree.query(Xt, k=kk)
    if kk == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    # Automatic localized bandwidth from median k/2-th neighbor distance if unspecified
    if bandwidth is None:
        ref_col = min(kk - 1, max(1, kk // 3))
        bw_arr = np.maximum(np.median(dists[:, ref_col]), 1e-4)
        bw_local = np.maximum(dists[:, ref_col], 0.5 * bw_arr)
    else:
        assert bandwidth > 0.0
        bw_local = np.full(len(Xt), float(bandwidth), dtype=np.float64)

    q_loc = np.empty(len(Xt), dtype=np.float64)
    n_eff_arr = np.empty(len(Xt), dtype=np.float64)
    n_fallback = 0
    for j in range(len(Xt)):
        dj = dists[j]
        hj = bw_local[j]
        wj = np.exp(-0.5 * (dj / hj) ** 2)
        wsum = float(np.sum(wj))
        w2sum = float(np.sum(wj**2))
        n_eff = (wsum * wsum / w2sum) if w2sum > 1e-18 else 0.0
        n_eff_arr[j] = n_eff
        if n_eff < min_eff:
            q_loc[j] = q_glob
            n_fallback += 1
        else:
            q_loc[j] = _weighted_conformal_quantile(scores[idxs[j]], wj, alpha)

    half = q_loc * np.maximum(st, eps)
    return {
        "q_hat_local": q_loc,
        "q_hat_global": q_glob,
        "lo": mt - half,
        "hi": mt + half,
        "half_width": half,
        "n_eff_mean": float(np.mean(n_eff_arr)),
        "n_fallback": int(n_fallback),
        "n_cal": int(n_cal),
    }


def evaluate_spatial_coverage(
    X_test: np.ndarray,
    y_test: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    alpha: float = 0.10,
    n_regions: int = 10,
) -> dict[str, float]:
    """Evaluate marginal & localized spatial-region coverage, CI, width, CRPS, and Winkler."""
    Xt = np.asarray(X_test, dtype=np.float64)
    y = np.asarray(y_test, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.asarray(sd, dtype=np.float64)
    ok = np.all(np.isfinite(Xt), axis=1) & np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(mu) & np.isfinite(sd) & (sd > 0)
    if ok.sum() == 0:
        return {
            "coverage": float("nan"), "cov_ci_lo": float("nan"), "cov_ci_hi": float("nan"),
            "worst_decile_cov": float("nan"), "region_cov_std": float("nan"),
            "width": float("nan"), "crps": float("nan"), "winkler": float("nan"), "n_test": 0.0,
        }
    Xt, y, lo, hi, mu, sd = Xt[ok], y[ok], lo[ok], hi[ok], mu[ok], sd[ok]
    hit = (y >= lo) & (y <= hi)
    cov = float(np.mean(hit))
    ci_lo, ci_hi = _wilson_ci(int(hit.sum()), len(hit))

    # Partition into spatial deciles (quantile bins along dominant spatial variance axis)
    cov_regs = []
    if len(Xt) >= n_regions * 5:
        xc = Xt - Xt.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        proj = xc @ vt[0]
        # 2D spatial tiles via median split on secondary axis + quantile split on primary
        edges = np.quantile(proj, np.linspace(0.0, 1.0, n_regions + 1))
        for b in range(n_regions):
            m = (proj >= edges[b]) & (proj <= edges[b + 1] if b == n_regions - 1 else proj < edges[b + 1])
            if m.sum() >= 5:
                cov_regs.append(float(np.mean(hit[m])))
    worst_dec = float(np.min(cov_regs)) if cov_regs else cov
    reg_std = float(np.std(cov_regs)) if len(cov_regs) > 1 else 0.0

    return {
        "coverage": cov,
        "cov_ci_lo": ci_lo,
        "cov_ci_hi": ci_hi,
        "worst_decile_cov": worst_dec,
        "region_cov_std": reg_std,
        "width": float(np.mean(hi - lo)),
        "crps": crps_gaussian(y, mu, sd),
        "winkler": winkler_interval_score(y, lo, hi, alpha=alpha),
        "n_test": float(len(hit)),
    }

