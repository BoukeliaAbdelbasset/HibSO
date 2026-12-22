"""Interface-detection metrics on a mesh against an analytic interface set."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import directed_hausdorff


def edge_crosses_level_set(mesh, phi_fn, tol_rel: float = 0.0) -> np.ndarray:
    """Interior edges whose endpoints lie on opposite sides of {phi = 0} (the edge intersects the interface)."""
    ie = mesh.interior
    p = mesh.verts[mesh.edge_pq[ie, 0]]
    q = mesh.verts[mesh.edge_pq[ie, 1]]
    return (phi_fn(p) * phi_fn(q)) < 0


def prf(pred: np.ndarray, truth: np.ndarray, weights: np.ndarray | None = None) -> dict:
    w = np.ones(len(pred)) if weights is None else weights
    tp = float(np.sum(w * (pred & truth)))
    fp = float(np.sum(w * (pred & ~truth)))
    fn = float(np.sum(w * (~pred & truth)))
    prec = tp / (tp + fp) if tp + fp > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if tp + fn > 0 else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return dict(precision=prec, recall=rec, f1=f1, tp=tp, fp=fp, fn=fn)


def interface_distances(pred_pts: np.ndarray, true_pts: np.ndarray, scale: float = 1.0) -> dict:
    """Symmetric Hausdorff and mean localisation errors between predicted interface midpoints and sampled truth."""
    if len(true_pts) == 0:
        return dict(hausdorff=np.nan, loc_err_pred_to_true=np.nan, loc_err_true_to_pred=np.nan)
    if len(pred_pts) == 0:
        return dict(hausdorff=np.inf, loc_err_pred_to_true=np.inf, loc_err_true_to_pred=np.inf)
    d_pt = cKDTree(true_pts).query(pred_pts)[0]
    d_tp = cKDTree(pred_pts).query(true_pts)[0]
    return dict(hausdorff=float(max(d_pt.max(), d_tp.max()) / scale), loc_err_pred_to_true=float(d_pt.mean() / scale),
                loc_err_true_to_pred=float(d_tp.mean() / scale))


def predicted_interfaces(g0: np.ndarray, g1: np.ndarray, thr: float = 0.5):
    """Classify edges: value discontinuity (C^-1): g0<thr; kink (C^0 not C^1): g0>=thr and g1<thr."""
    c_m1 = g0 < thr
    c_0 = (~c_m1) & (g1 < thr)
    return c_m1, c_0
