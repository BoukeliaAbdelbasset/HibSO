"""Bootstrap and perturbation stability selection for HiBSO-IE interfaces (v4).

MATH_SPEC
---------
Across B replicates perturbing training observations (bootstrap resampling) and optional
additive noise / mesh perturbation, refit the operator and extract the active interface set
I^{(b)} (top `top_frac` edges by J0, or edges exceeding threshold). For each reference edge e
with midpoint m_e and unit normal n_e, compute:

    S_e = (1 / B) * sum_{b=1}^{B} 1(min_{m in I^{(b)}} ||m_e - m|| <= match_tol)

along with:
  - Wilson 95% binomial confidence interval [S_lo, S_hi]
  - jump_mag_sd: empirical std of J_e^(0) across replicates
  - location_shift_sd: std of signed normal distance (m^* - m_e) . n_e to matched edge
  - length_weighted_stability: sum(ell_e * S_e) / sum(ell_e) over reference active edges
  - hd95_to_ref: 95th percentile symmetric distance from I^{(b)} to I^{ref}

S_e is an empirical selection frequency, NOT a calibrated probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..models.hibso_l1 import HiBSOL1Config, HiBSOL1Fit, HiBSOL1Model


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _active_mask(J0: np.ndarray, top_frac: float) -> np.ndarray:
    k = max(1, int(round(top_frac * len(J0))))
    mask = np.zeros(len(J0), dtype=bool)
    mask[np.argsort(J0)[::-1][:k]] = True
    return mask


def compute_interface_stability(
    fit: HiBSOL1Fit,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    n_boot: int = 16,
    top_frac: float = 0.08,
    match_tol: float | None = None,
    noise_jitter_frac: float = 0.0,
    seed: int = 0,
    dataset: str = "",
    sample: str = "",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute bootstrap edge stability S_e, jump-magnitude SD, and boundary-location shift SD."""
    X = np.asarray(X_train, dtype=np.float64)
    Y2 = np.asarray(Y_train, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    N = X.shape[0]
    ops = fit.ops
    mesh = ops.mesh
    ie = mesh.interior
    ne = len(ie)
    mid = mesh.midpoints[ie]
    nrm = mesh.normals[ie]
    ell = ops.ell

    if match_tol is None:
        match_tol = float(np.clip(2.0 * np.median(ell), 0.03, 0.10))

    ref_active = _active_mask(fit.J0, top_frac)
    ref_pts = mid[ref_active]

    # Reuse precomputed operators across bootstrap replicates for high speed!
    cfg_boot = HiBSOL1Config(**fit.cfg.to_dict())
    cfg_boot.max_iter = min(fit.cfg.max_iter, 10)
    model = HiBSOL1Model(mesh, cfg_boot, ops=ops)
    rng = np.random.default_rng(seed)

    # Global training residual SD if noise jitter requested
    yhat_tr, inside_tr = fit.predict(X, snap=True)
    ok = inside_tr & np.all(np.isfinite(yhat_tr), axis=1)
    glob_sd = float(np.std(Y2[ok] - yhat_tr[ok])) if ok.sum() >= 6 else float(np.sqrt(np.mean(fit.sigma2)))

    counts = np.zeros(ne, dtype=np.int64)
    J0_reps = np.zeros((n_boot, ne), dtype=np.float64)
    shifts = [[] for _ in range(ne)]
    hd95_list = []

    for b in range(n_boot):
        idx = rng.integers(0, N, size=N)
        Xb = X[idx]
        Yb = Y2[idx].copy()
        if noise_jitter_frac > 0.0:
            Yb += rng.normal(0.0, noise_jitter_frac * max(glob_sd, 1e-6), size=Yb.shape)
        fb = model.fit(Xb, Yb, sigma2=fit.sigma2)
        J0_reps[b] = fb.J0
        act_b = _active_mask(fb.J0, top_frac)
        pts_b = mid[act_b]
        tree_b = cKDTree(pts_b)
        dists, nn = tree_b.query(mid, k=1)
        matched = dists <= match_tol
        counts += matched.astype(np.int64)
        # Normal-projected boundary shift for matched edges
        matched_idx = np.where(matched)[0]
        if len(matched_idx):
            disp = pts_b[nn[matched_idx]] - mid[matched_idx]
            proj = np.sum(disp * nrm[matched_idx], axis=1)
            for ei, pv in zip(matched_idx, proj):
                shifts[ei].append(float(pv))
        # Symmetric HD95 between active interface sets
        d_rb = tree_b.query(ref_pts, k=1)[0]
        d_br = cKDTree(ref_pts).query(pts_b, k=1)[0]
        hd95_list.append(float(max(np.percentile(d_rb, 95), np.percentile(d_br, 95))))

    S = counts / max(n_boot, 1)
    S_lo = np.zeros(ne, dtype=np.float64)
    S_hi = np.zeros(ne, dtype=np.float64)
    loc_sd = np.full(ne, np.nan, dtype=np.float64)
    loc_mean = np.full(ne, np.nan, dtype=np.float64)
    for e in range(ne):
        S_lo[e], S_hi[e] = _wilson_ci(int(counts[e]), n_boot)
        if len(shifts[e]) >= 2:
            loc_sd[e] = float(np.std(shifts[e], ddof=1))
            loc_mean[e] = float(np.mean(shifts[e]))
        elif len(shifts[e]) == 1:
            loc_sd[e] = 0.0
            loc_mean[e] = float(shifts[e][0])

    J0_sd = np.std(J0_reps, axis=0, ddof=1) if n_boot > 1 else np.zeros(ne)
    J0_mean = np.mean(J0_reps, axis=0)

    df = pd.DataFrame({
        "dataset": dataset,
        "sample": sample,
        "edge_idx": np.arange(ne, dtype=np.int64),
        "ref_active": ref_active,
        "n_boot": int(n_boot),
        "n_matched": counts,
        "S_e": S,
        "S_ci_lo": S_lo,
        "S_ci_hi": S_hi,
        "J0_boot_mean": J0_mean,
        "J0_boot_sd": J0_sd,
        "location_shift_mean": loc_mean,
        "location_shift_sd": loc_sd,
        "match_tol": float(match_tol),
        "ell": ell,
    })

    act_w = ell[ref_active]
    summary = {
        "n_boot": int(n_boot),
        "active_mean_stability": float(np.mean(S[ref_active])),
        "active_length_weighted_stability": float(np.sum(act_w * S[ref_active]) / max(np.sum(act_w), 1e-12)),
        "inactive_mean_stability": float(np.mean(S[~ref_active])) if np.any(~ref_active) else 0.0,
        "mean_hd95": float(np.mean(hd95_list)),
        "std_hd95": float(np.std(hd95_list)),
        "mean_active_location_shift_sd": float(np.nanmean(loc_sd[ref_active])) if np.any(np.isfinite(loc_sd[ref_active])) else float("nan"),
    }
    return df, summary

