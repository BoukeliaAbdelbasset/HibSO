"""Separated uncertainty decomposition for HiBSO-IE (v4).

Explicitly distinguishes five separate uncertainty components at every interior edge:
  1. `expr_pred_sd`       — predictive field uncertainty (expression noise at edge midpoint)
  2. `jump_mag_sd`        — bootstrap uncertainty in jump magnitude J_e^(0)
  3. `location_shift_sd`  — bootstrap boundary-location variance along edge normal
  4. `selection_ci_width` — stability-selection binomial interval width (S_hi - S_lo)
  5. `mesh_h_e`           — local triangulation element height (geometric discretization scale)

These quantities are NEVER collapsed into a single scalar score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_separated_uncertainty(
    edge_evidence: pd.DataFrame,
    stability_df: pd.DataFrame,
    conformal_mid_width: np.ndarray | None = None,
) -> pd.DataFrame:
    """Assemble separated uncertainty components per interior edge."""
    merged = edge_evidence[["dataset", "sample", "edge_idx", "J0", "local_sigma0", "h_e", "ell"]].merge(
        stability_df[["edge_idx", "ref_active", "S_e", "S_ci_lo", "S_ci_hi", "J0_boot_sd", "location_shift_sd"]],
        on="edge_idx",
        how="left",
    )
    out = pd.DataFrame({
        "dataset": merged["dataset"],
        "sample": merged["sample"],
        "edge_idx": merged["edge_idx"],
        "ref_active": merged["ref_active"].astype(bool),
        "expr_pred_sd": merged["local_sigma0"].astype(float),
        "expr_conformal_halfwidth": (
            np.asarray(conformal_mid_width, dtype=np.float64)
            if conformal_mid_width is not None
            else np.full(len(merged), np.nan, dtype=np.float64)
        ),
        "jump_mag_sd": merged["J0_boot_sd"].astype(float),
        "jump_rel_cv": merged["J0_boot_sd"].astype(float) / np.maximum(merged["J0"].astype(float), 1e-6),
        "location_shift_sd": merged["location_shift_sd"].astype(float),
        "selection_freq": merged["S_e"].astype(float),
        "selection_ci_width": (merged["S_ci_hi"] - merged["S_ci_lo"]).astype(float),
        "mesh_h_e": merged["h_e"].astype(float),
    })
    return out

