"""Quantitative Type 3 boundary-agreement metrics against independent histological annotations."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon


def extract_label_boundary_points(X: np.ndarray, labels: np.ndarray, k_nn: int = 6) -> np.ndarray:
    """Extract expression-blind boundary midpoints between kNN pairs with distinct labels."""
    X = np.asarray(X, dtype=np.float64)
    lab = np.asarray(labels)
    if len(X) < 4:
        return np.empty((0, 2), dtype=np.float64)
    kk = min(max(2, int(k_nn) + 1), len(X))
    _, idxs = cKDTree(X).query(X, k=kk)
    bdy = []
    for nb in range(1, kk):
        diff = lab != lab[idxs[:, nb]]
        if np.any(diff):
            bdy.append(0.5 * (X[diff] + X[idxs[diff, nb]]))
    if not bdy:
        return np.empty((0, 2), dtype=np.float64)
    return np.vstack(bdy)


def compute_boundary_agreement(
    mids: np.ndarray,
    ell_med: float,
    flagged_mask: np.ndarray,
    gt_bdy_pts: np.ndarray,
    hom_interior_mask: np.ndarray | None = None,
    cavity_rim_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute symmetric Hausdorff/HD95, distance-tolerant F1/P/R, and false-alarm rates.

    All distances are normalized by `ell_med` (median interior mesh edge length).
    When `flagged_mask` selects 0 edges, Hausdorff distances are `NaN`, recall/F1 are `0.0`,
    precision is `NaN`, and both false-alarm rates are `0.0`.
    """
    mids = np.asarray(mids, dtype=np.float64)
    fm = np.asarray(flagged_mask, dtype=bool)
    gt = np.asarray(gt_bdy_pts, dtype=np.float64)
    ell = max(float(ell_med), 1e-12)

    n_flag = int(np.sum(fm))
    n_gt = int(len(gt))
    hom_far = float(np.mean(fm[hom_interior_mask])) if (hom_interior_mask is not None and np.any(hom_interior_mask)) else float("nan")
    cav_far = float(np.mean(fm[cavity_rim_mask])) if (cavity_rim_mask is not None and np.any(cavity_rim_mask)) else float("nan")

    out: dict[str, float] = {
        "n_edges": float(len(mids)),
        "n_flagged": float(n_flag),
        "frac_flagged": float(n_flag / max(len(mids), 1)),
        "n_gt_bdy_pts": float(n_gt),
        "hd_sym_ell": float("nan"),
        "hd95_ell": float("nan"),
        "hom_interior_far": hom_far,
        "cavity_rim_far": cav_far,
    }
    if n_flag == 0 or n_gt == 0:
        for t in ("0p5", "1p0", "2p0"):
            out[f"prec_{t}ell"] = float("nan")
            out[f"rec_{t}ell"] = 0.0
            out[f"f1_{t}ell"] = 0.0
        return out

    pf = mids[fm]
    d_p2g = cKDTree(gt).query(pf, k=1)[0] / ell
    d_g2p = cKDTree(pf).query(gt, k=1)[0] / ell
    out["hd_sym_ell"] = float(max(np.max(d_p2g), np.max(d_g2p)))
    out["hd95_ell"] = float(max(np.percentile(d_p2g, 95.0), np.percentile(d_g2p, 95.0)))

    for label, tol in (("0p5", 0.5), ("1p0", 1.0), ("2p0", 2.0)):
        prec = float(np.mean(d_p2g <= tol))
        rec = float(np.mean(d_g2p <= tol))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        out[f"prec_{label}ell"] = prec
        out[f"rec_{label}ell"] = rec
        out[f"f1_{label}ell"] = f1
    return out


def paired_bootstrap_ci_and_wilcoxon(
    a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> dict[str, float]:
    """Paired mean difference (a - b), 5,000-resample bootstrap 95% CI, and two-sided Wilcoxon p."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(aa) & np.isfinite(bb)
    aa, bb = aa[ok], bb[ok]
    if len(aa) == 0:
        return {"n_pairs": 0.0, "mean_diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "wilcoxon_p": float("nan")}
    diff = aa - bb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bmeans = diff[idx].mean(axis=1)
    p_val = float("nan")
    if len(diff) >= 5 and np.any(np.abs(diff) > 1e-12):
        try:
            p_val = float(wilcoxon(aa, bb).pvalue)
        except ValueError:
            p_val = float("nan")
    return {
        "n_pairs": float(len(diff)),
        "mean_diff": float(np.mean(diff)),
        "ci_lo": float(np.quantile(bmeans, 0.025)),
        "ci_hi": float(np.quantile(bmeans, 0.975)),
        "wilcoxon_p": p_val,
    }

