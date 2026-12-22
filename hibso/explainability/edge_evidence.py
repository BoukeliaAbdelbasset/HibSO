"""Native edge-evidence profile for HiBSO-IE (v4).

MATH_SPEC
---------
For every interior edge e in E_int of a fitted broken Bernstein-Bezier spline model,
the Edge Evidence Profile preserves separate statistical dimensions (never collapsed
into a single uncalibrated probability):

    E_e = [J_e^(0), J_e^(1), Z_e^(0), Z_e^(1), alpha_e, Delta_e, S_e, U_e]

This module computes the first five intrinsic quantities (jumps, training-only
noise-normalized Z-scores, effective penalties, and geometric descriptors) and defines
the unified `HiBSOExplanation` container returned by `explain_model(...)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..models.hibso_l1 import HiBSOL1Fit
from ..models.noise_estimators import estimate_noise_local_heteroscedastic

_MAD_NORM = 0.6744897501960817


@dataclass
class HiBSOExplanation:
    """Unified output container for HiBSO-IE model-faithful interface explanations."""

    edge_evidence: pd.DataFrame
    counterfactual_effects: pd.DataFrame
    interface_stability: pd.DataFrame
    interface_uncertainty: pd.DataFrame
    group_attribution: pd.DataFrame | None = None
    faithfulness: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dataframes(self) -> dict[str, pd.DataFrame]:
        out = {
            "edge_evidence": self.edge_evidence,
            "counterfactual_effects": self.counterfactual_effects,
            "interface_stability": self.interface_stability,
            "interface_uncertainty": self.interface_uncertainty,
        }
        if self.group_attribution is not None:
            out["group_attribution"] = self.group_attribution
        return out


def compute_edge_evidence(
    fit: HiBSOL1Fit,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    local_k: int = 20,
    dataset: str = "",
    sample: str = "",
    cohort: str = "",
    eps: float = 1e-6,
) -> pd.DataFrame:
    """Compute per-edge jump magnitudes, training-side noise-normalized Z-scores, and geometry."""
    X = np.asarray(X_train, dtype=np.float64)
    Y2 = np.asarray(Y_train, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    assert X.shape[0] == Y2.shape[0] and np.all(np.isfinite(X)) and np.all(np.isfinite(Y2))

    ops = fit.ops
    mesh = ops.mesh
    ie = mesh.interior
    ne = len(ie)
    mid = mesh.midpoints[ie]
    nrm = mesh.normals[ie]
    ell = ops.ell
    h_e = ops.h
    tri_p = mesh.edge_tris[ie, 0]
    tri_m = mesh.edge_tris[ie, 1]

    # Training-side local residual scale (never uses validation/test labels)
    yhat_tr, inside_tr = fit.predict(X, snap=True)
    ok = inside_tr & np.all(np.isfinite(yhat_tr), axis=1)
    if ok.sum() >= 6:
        res_tr = Y2[ok] - yhat_tr[ok]
        pt_sd = estimate_noise_local_heteroscedastic(X[ok], res_tr, k=min(local_k, int(ok.sum())))
        tree = cKDTree(X[ok])
        kk = max(3, min(10, int(ok.sum())))
        _, idx = tree.query(mid, k=kk)
        edge_sd0 = np.median(pt_sd[idx], axis=1)
    else:
        glob_sd = float(np.sqrt(np.mean(fit.sigma2)))
        edge_sd0 = np.full(ne, max(glob_sd, eps), dtype=np.float64)

    edge_sd0 = np.maximum(edge_sd0, eps)
    # Dimensionally matched normal-derivative noise scale (value noise divided by local element height)
    edge_sd1 = np.maximum(edge_sd0 / np.maximum(h_e, eps), eps)

    # Note: H0 quadrature integrates across n_q points; divide by sqrt(ell * ...) is already baked into operators.
    # Normalize J0, J1 directly against local training residual scale for dimensionless evidence Z0, Z1.
    J0 = np.asarray(fit.J0, dtype=np.float64)
    J1 = np.asarray(fit.J1, dtype=np.float64)
    Z0 = J0 / edge_sd0
    Z1 = J1 / edge_sd1

    # Channel count & per-edge max-channel jump fraction (concentration across G genes)
    G = Y2.shape[1]
    nq = ops.J.nq
    H0C = (ops.J.H0 @ fit.C).reshape(ne, nq, G)
    ch_energy = np.sum(H0C**2, axis=1)  # (ne, G)
    tot_energy = np.sum(ch_energy, axis=1)
    top_ch_frac = np.where(tot_energy > eps**2, np.max(ch_energy, axis=1) / np.maximum(tot_energy, eps**2), 0.0)

    df = pd.DataFrame({
        "dataset": dataset,
        "sample": sample,
        "cohort": cohort,
        "edge_idx": np.arange(ne, dtype=np.int64),
        "global_edge_idx": ie.astype(np.int64),
        "tri_plus": tri_p.astype(np.int64),
        "tri_minus": tri_m.astype(np.int64),
        "mid_x": mid[:, 0],
        "mid_y": mid[:, 1],
        "norm_x": nrm[:, 0],
        "norm_y": nrm[:, 1],
        "ell": ell,
        "h_e": h_e,
        "J0": J0,
        "J1": J1,
        "local_sigma0": edge_sd0,
        "local_sigma1": edge_sd1,
        "Z0": Z0,
        "Z1": Z1,
        "alpha0_eff": np.asarray(fit.alpha0_eff, dtype=np.float64),
        "alpha1_eff": np.asarray(fit.alpha1_eff, dtype=np.float64),
        "r0": np.asarray(fit.r0, dtype=np.float64),
        "r1": np.asarray(fit.r1, dtype=np.float64),
        "top_channel_energy_frac": top_ch_frac,
    })
    assert np.all(np.isfinite(df[["J0", "J1", "Z0", "Z1", "alpha0_eff", "alpha1_eff"]].to_numpy()))
    return df

