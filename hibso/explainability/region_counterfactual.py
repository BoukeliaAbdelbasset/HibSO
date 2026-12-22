"""Exact region-level counterfactual predictive necessity (Delta_R) via KKT equality constraints."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..interface_inference.interface_regions import InterfaceRegion
from ..models.hibso_l1 import HiBSOL1Fit
from ..splines.evaluation import point_matrix
from .hard_constraint_solver import fit_constrained_hibso_l1


def evaluate_region_counterfactuals(
    free_fit: HiBSOL1Fit,
    regions: list[InterfaceRegion],
    X_val: np.ndarray,
    Y_val: np.ndarray,
    radius: float | None = None,
    mode: str = "irls",
    max_iter: int = 8,
    dataset: str = "",
    sample: str = "",
    cohort: str = "",
    donor_uid: str = "",
    region_role: str = "candidate",
) -> pd.DataFrame:
    """Evaluate exact held-out regional predictive necessity Delta_R = L_val(C_R) - L_val(C_free).

    Uses exact KKT equality constraints U_R C_R = 0 (NOT finite penalty approximations).
    """
    Xv = np.asarray(X_val, dtype=np.float64)
    Yv = np.asarray(Y_val, dtype=np.float64)
    if Yv.ndim == 1:
        Yv = Yv[:, None]
    if not regions:
        return pd.DataFrame()

    ops = free_fit.ops
    mesh = ops.mesh
    ie = mesh.interior
    mid = mesh.midpoints[ie]

    B_val, inside = point_matrix(mesh, Xv, free_fit.cfg.degree, snap=True)
    ok = inside & np.all(np.isfinite(Yv), axis=1)
    if ok.sum() == 0:
        return pd.DataFrame()
    Xv_ok, Yv_ok, B_ok = Xv[ok], Yv[ok], B_val[ok]

    if radius is None:
        radius = float(np.clip(4.0 * np.median(ops.ell), 0.06, 0.25))

    pred_free = B_ok @ free_fit.C
    err2_free = np.mean((pred_free - Yv_ok) ** 2, axis=1)  # per-point MSE across channels
    glob_mse_free = float(np.mean(err2_free))

    rows = []
    for reg in regions:
        t0 = time.perf_counter()
        sol = fit_constrained_hibso_l1(free_fit, reg.edge_indices, mode=mode, max_iter=max_iter)
        wall_s = time.perf_counter() - t0

        pred_r = B_ok @ sol.C
        err2_r = np.mean((pred_r - Yv_ok) ** 2, axis=1)
        glob_mse_r = float(np.mean(err2_r))

        # Local held-out points within `radius` of ANY edge midpoint in region R
        r_mids = mid[reg.edge_indices]
        dists = np.min(np.linalg.norm(Xv_ok[:, None, :] - r_mids[None, :, :], axis=2), axis=1)
        loc_mask = dists <= radius
        n_loc = int(loc_mask.sum())
        if n_loc >= 3:
            mse_loc_free = float(np.mean(err2_free[loc_mask]))
            mse_loc_r = float(np.mean(err2_r[loc_mask]))
            delta_loc = mse_loc_r - mse_loc_free
            delta_rmse_loc = float(np.sqrt(mse_loc_r) - np.sqrt(mse_loc_free))
        else:
            mse_loc_free = mse_loc_r = delta_loc = delta_rmse_loc = float("nan")

        delta_glob = glob_mse_r - glob_mse_free
        rows.append({
            "dataset": dataset,
            "sample": sample,
            "cohort": cohort,
            "donor_uid": donor_uid,
            "region_id": int(reg.region_id),
            "role": region_role,
            "n_edges": int(reg.n_edges),
            "total_length": float(reg.total_length),
            "mean_score": float(reg.mean_score),
            "centroid_x": float(reg.centroid[0]),
            "centroid_y": float(reg.centroid[1]),
            "n_local_val": n_loc,
            "radius": float(radius),
            "mse_local_free": mse_loc_free,
            "mse_local_constrained": mse_loc_r,
            "delta_R_local": delta_loc,
            "delta_R_rmse_local": delta_rmse_loc,
            "delta_R_global": delta_glob,
            "delta_R_per_length": (delta_loc / max(reg.total_length, 1e-6)) if np.isfinite(delta_loc) else float("nan"),
            "primal_feasibility": float(sol.primal_feasibility),
            "kkt_stationarity": float(sol.kkt_stationarity),
            "constraint_rank": int(sol.constraint_rank),
            "raw_constraint_rows": int(sol.raw_rows),
            "schur_cond": float(sol.schur_cond),
            "wall_s": float(wall_s),
            "supported": bool(np.isfinite(delta_loc) and delta_loc > 0.0),
        })
    return pd.DataFrame(rows)

