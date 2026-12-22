"""Pure geometry & sampling features per interior edge + geometry-only confounding baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..geometry.triangulation import Mesh

GEOM_FEATURE_COLS = [
    "ell",
    "h_e",
    "area_sum",
    "area_ratio",
    "aspect_max",
    "cos_2theta",
    "sin_2theta",
    "local_density",
    "dist_outer_bdy",
    "dist_cavity",
]


def _tri_aspect_ratios(mesh: Mesh) -> np.ndarray:
    """Ratio of max edge length^2 to triangle area (scale-invariant anisotropy measure)."""
    v = mesh.verts[mesh.tris]
    l0 = np.linalg.norm(v[:, 1] - v[:, 0], axis=1)
    l1 = np.linalg.norm(v[:, 2] - v[:, 1], axis=1)
    l2 = np.linalg.norm(v[:, 0] - v[:, 2], axis=1)
    lmax = np.maximum(np.maximum(l0, l1), l2)
    return (lmax * lmax) / np.maximum(mesh.areas, 1e-12)


def extract_edge_geometry_features(mesh: Mesh, X_obs: np.ndarray) -> pd.DataFrame:
    """Compute 10 pure geometry/sampling-density features per interior edge (ZERO expression labels)."""
    X_obs = np.asarray(X_obs, dtype=np.float64)
    ie = mesh.interior
    mid = mesh.midpoints[ie]
    nrm = mesh.normals[ie]
    ell = mesh.lengths[ie]
    h_e = mesh.edge_height()[ie]
    tp = mesh.edge_tris[ie, 0]
    tm = mesh.edge_tris[ie, 1]
    ap = mesh.areas[tp]
    am = mesh.areas[tm]
    area_sum = ap + am
    area_ratio = np.maximum(ap, am) / np.maximum(np.minimum(ap, am), 1e-12)
    ar = _tri_aspect_ratios(mesh)
    aspect_max = np.maximum(ar[tp], ar[tm])

    # Orientation invariant to normal flip (2*theta)
    theta = np.arctan2(nrm[:, 1], nrm[:, 0])
    cos_2t = np.cos(2.0 * theta)
    sin_2t = np.sin(2.0 * theta)

    # Local sampling density (observations within radius 2 * median edge length)
    rad = float(np.clip(2.0 * np.median(ell), 0.03, 0.15))
    tree_obs = cKDTree(X_obs)
    counts = np.array([len(lst) for lst in tree_obs.query_ball_point(mid, r=rad)], dtype=np.float64)
    local_density = counts / (np.pi * rad * rad)

    # Distance to outer boundary vs internal cavities (using boundary edge midpoints)
    be = mesh.boundary
    if len(be) > 0:
        b_mid = mesh.midpoints[be]
        # Separate outer hull boundary from internal cavities using Mesh.domain if available
        if mesh.domain is not None:
            outer_pts, hole_pts = [], []
            for poly in mesh.domain.polygons:
                outer_pts.append(np.asarray(poly.exterior.coords, dtype=np.float64))
                for h in poly.interiors:
                    hole_pts.append(np.asarray(h.coords, dtype=np.float64))
            if outer_pts:
                d_outer = cKDTree(np.vstack(outer_pts)).query(mid, k=1)[0]
            else:
                d_outer = cKDTree(b_mid).query(mid, k=1)[0]
            if hole_pts:
                d_cav = cKDTree(np.vstack(hole_pts)).query(mid, k=1)[0]
            else:
                d_cav = np.full(len(ie), 1.0, dtype=np.float64)
        else:
            d_outer = cKDTree(b_mid).query(mid, k=1)[0]
            d_cav = np.full(len(ie), 1.0, dtype=np.float64)
    else:
        d_outer = np.full(len(ie), 1.0, dtype=np.float64)
        d_cav = np.full(len(ie), 1.0, dtype=np.float64)

    return pd.DataFrame({
        "edge_idx": np.arange(len(ie), dtype=np.int64),
        "ell": ell,
        "h_e": h_e,
        "area_sum": area_sum,
        "area_ratio": np.log1p(np.minimum(area_ratio, 100.0)),
        "aspect_max": np.log1p(np.minimum(aspect_max, 100.0)),
        "cos_2theta": cos_2t,
        "sin_2theta": sin_2t,
        "local_density": np.log1p(local_density),
        "dist_outer_bdy": d_outer,
        "dist_cavity": d_cav,
    })


def evaluate_geometry_only_baseline(
    geom_df: pd.DataFrame,
    raw_scores: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> dict[str, object]:
    """Out-of-sample Ridge & HistGBDT R^2 predicting raw J0 strictly from geometry features."""
    Xg = geom_df[GEOM_FEATURE_COLS].to_numpy(dtype=np.float64)
    y = np.asarray(raw_scores, dtype=np.float64)
    ok = np.all(np.isfinite(Xg), axis=1) & np.isfinite(y)
    Xg, y = Xg[ok], y[ok]
    assert len(y) >= 20, "Need >=20 finite edges for geometry-only baseline"

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred_ridge = np.empty_like(y)
    pred_gbm = np.empty_like(y)
    coefs = []
    for tr, te in kf.split(Xg):
        rg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        rg.fit(Xg[tr], y[tr])
        pred_ridge[te] = rg.predict(Xg[te])
        coefs.append(np.abs(rg.named_steps["ridge"].coef_))

        gb = HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.08, random_state=seed)
        gb.fit(Xg[tr], y[tr])
        pred_gbm[te] = gb.predict(Xg[te])

    r2_ridge = float(r2_score(y, pred_ridge))
    r2_gbm = float(r2_score(y, pred_gbm))
    rho_ridge = float(np.corrcoef(y, pred_ridge)[0, 1]) if np.std(pred_ridge) > 1e-12 else 0.0
    rho_gbm = float(np.corrcoef(y, pred_gbm)[0, 1]) if np.std(pred_gbm) > 1e-12 else 0.0
    mean_coef = np.mean(coefs, axis=0)
    feat_imp = {c: float(v) for c, v in zip(GEOM_FEATURE_COLS, mean_coef / max(float(mean_coef.sum()), 1e-12))}

    return {
        "r2_ridge": r2_ridge,
        "r2_gbm": r2_gbm,
        "corr_ridge": rho_ridge,
        "corr_gbm": rho_gbm,
        "pred_ridge": pred_ridge,
        "pred_gbm": pred_gbm,
        "feature_importance": feat_imp,
    }

