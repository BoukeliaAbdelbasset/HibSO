"""Forensic geometry-confounding diagnostics: Ridge, Spline-GAM & HistGBDT (HiBSO v5.1).

Evaluates both within-slide CV and cross-patient held-out R^2 predicting raw J0 from pure
geometry/sampling features, plus the 5-stage mechanical-reduction audit comparing:
  1. raw J0
  2. null-centered (J0 - med_null)
  3. null-scaled (Z_GCIE)
  4. cluster-FWER significance indicator
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from ..interface_inference.geometry_conditioning import GEOM_FEATURE_COLS


def fit_predict_geometry_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int = 0,
) -> dict[str, tuple[np.ndarray, dict[str, float] | None]]:
    """Fit Ridge, Spline-GAM, and HistGBDT strictly on training edges and predict on test edges."""
    rg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    rg.fit(X_tr, y_tr)
    p_rg = rg.predict(X_te)
    coef_abs = np.abs(rg.named_steps["ridge"].coef_)
    imp = {c: float(v) for c, v in zip(GEOM_FEATURE_COLS, coef_abs / max(float(coef_abs.sum()), 1e-12))}

    gam = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=4, degree=2, include_bias=False, extrapolation="linear"),
        Ridge(alpha=20.0),
    )
    gam.fit(X_tr, y_tr)
    p_gam = gam.predict(X_te)

    gb = HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.08, random_state=seed)
    gb.fit(X_tr, y_tr)
    p_gb = gb.predict(X_te)

    return {
        "ridge": (p_rg, imp),
        "gam": (p_gam, None),
        "gbm": (p_gb, None),
    }


def evaluate_geometry_three_models_cv(
    geom_df: pd.DataFrame,
    raw_scores: np.ndarray,
    n_splits: int = 5,
    seed: int = 0,
) -> dict[str, object]:
    """5-fold edge CV for Ridge, Spline-GAM, and HistGBDT predicting raw J0 from geometry alone."""
    Xg = geom_df[GEOM_FEATURE_COLS].to_numpy(dtype=np.float64)
    y = np.asarray(raw_scores, dtype=np.float64)
    ok = np.all(np.isfinite(Xg), axis=1) & np.isfinite(y)
    Xg, y = Xg[ok], y[ok]
    assert len(y) >= 25
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = {k: np.empty_like(y) for k in ("ridge", "gam", "gbm")}
    imps = []
    for tr, te in kf.split(Xg):
        res = fit_predict_geometry_models(Xg[tr], y[tr], Xg[te], seed=seed)
        for k, (pk, ik) in res.items():
            preds[k][te] = pk
            if ik is not None:
                imps.append([ik[c] for c in GEOM_FEATURE_COLS])
    mean_imp = np.mean(imps, axis=0)
    return {
        "r2_ridge": float(r2_score(y, preds["ridge"])),
        "r2_gam": float(r2_score(y, preds["gam"])),
        "r2_gbm": float(r2_score(y, preds["gbm"])),
        "pred_ridge": preds["ridge"],
        "pred_gam": preds["gam"],
        "pred_gbm": preds["gbm"],
        "feature_importance": {c: float(v) for c, v in zip(GEOM_FEATURE_COLS, mean_imp)},
    }


def evaluate_cross_patient_geometry(
    df_edges: pd.DataFrame,
    target_col: str = "J0_obs",
    patient_col: str = "donor_uid",
    seed: int = 0,
) -> pd.DataFrame:
    """Leave-one-patient-out R^2 predicting raw J0 strictly from geometry on UNSEEN patients."""
    patients = sorted(df_edges[patient_col].unique())
    rows = []
    for pt in patients:
        te_m = df_edges[patient_col] == pt
        tr_m = ~te_m
        if tr_m.sum() < 50 or te_m.sum() < 20:
            continue
        X_tr = df_edges.loc[tr_m, GEOM_FEATURE_COLS].to_numpy(dtype=np.float64)
        y_tr = df_edges.loc[tr_m, target_col].to_numpy(dtype=np.float64)
        X_te = df_edges.loc[te_m, GEOM_FEATURE_COLS].to_numpy(dtype=np.float64)
        y_te = df_edges.loc[te_m, target_col].to_numpy(dtype=np.float64)
        res = fit_predict_geometry_models(X_tr, y_tr, X_te, seed=seed)
        row = {"donor_uid": str(pt), "n_edges_test": int(te_m.sum())}
        for k, (pk, _) in res.items():
            row[f"r2_{k}"] = float(r2_score(y_te, pk))
            row[f"spearman_{k}"] = float(spearmanr(y_te, pk).statistic) if np.std(pk) > 1e-12 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def audit_mechanical_correlation_stages(
    J_obs: np.ndarray,
    J_null_med: np.ndarray,
    Z_gcie: np.ndarray,
    cluster_sig_mask: np.ndarray,
    geom_pred: np.ndarray,
    perm_fit_J0: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare correlation with geometry prediction & permuted fit across 4 transformation stages."""
    def _sp(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        return float(spearmanr(a, b).statistic)

    centered = J_obs - J_null_med
    sig_f = np.asarray(cluster_sig_mask, dtype=np.float64)
    out = {
        "rho_geom_raw": _sp(J_obs, geom_pred),
        "rho_geom_centered": _sp(centered, geom_pred),
        "rho_geom_z_gcie": _sp(Z_gcie, geom_pred),
        "rho_geom_cluster_sig": _sp(sig_f, geom_pred),
    }
    if perm_fit_J0 is not None:
        out.update({
            "rho_perm_raw": _sp(J_obs, perm_fit_J0),
            "rho_perm_centered": _sp(centered, perm_fit_J0),
            "rho_perm_z_gcie": _sp(Z_gcie, perm_fit_J0),
            "rho_perm_cluster_sig": _sp(sig_f, perm_fit_J0),
        })
    return out

