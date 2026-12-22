"""Unit tests for Phase 3 Type 3 boundary-agreement evaluation metrics."""
from __future__ import annotations

import numpy as np

from hibso.evaluation.boundary_metrics import (
    compute_boundary_agreement,
    extract_label_boundary_points,
    paired_bootstrap_ci_and_wilcoxon,
)


def test_extract_label_boundary_points_finds_vertical_interface():
    gx, gy = np.meshgrid(np.linspace(0.05, 0.95, 10), np.linspace(0.05, 0.95, 10))
    X = np.column_stack([gx.ravel(), gy.ravel()])
    labels = (X[:, 0] >= 0.5).astype(int)
    bdy = extract_label_boundary_points(X, labels, k_nn=4)
    assert len(bdy) >= 10
    assert np.allclose(bdy[:, 0], 0.5, atol=0.06)


def test_compute_boundary_agreement_exact_and_empty_cases():
    gt = np.column_stack([np.full(20, 0.5), np.linspace(0.05, 0.95, 20)])
    # Perfect match on the interface + zero false alarms
    mids = np.vstack([gt, np.column_stack([np.full(10, 0.1), np.linspace(0.1, 0.9, 10)])])
    flagged = np.zeros(len(mids), dtype=bool)
    flagged[:20] = True
    hom = np.zeros(len(mids), dtype=bool)
    hom[20:] = True
    cav = np.zeros(len(mids), dtype=bool)
    cav[25:] = True

    res = compute_boundary_agreement(mids, ell_med=0.05, flagged_mask=flagged, gt_bdy_pts=gt, hom_interior_mask=hom, cavity_rim_mask=cav)
    assert res["hd_sym_ell"] == 0.0
    assert res["hd95_ell"] == 0.0
    assert res["f1_0p5ell"] == 1.0
    assert res["f1_1p0ell"] == 1.0
    assert res["f1_2p0ell"] == 1.0
    assert res["hom_interior_far"] == 0.0
    assert res["cavity_rim_far"] == 0.0

    # Empty prediction mask handled cleanly without exceptions
    res0 = compute_boundary_agreement(mids, ell_med=0.05, flagged_mask=np.zeros(len(mids), dtype=bool), gt_bdy_pts=gt, hom_interior_mask=hom, cavity_rim_mask=cav)
    assert res0["n_flagged"] == 0.0
    assert np.isnan(res0["hd95_ell"]) and res0["f1_1p0ell"] == 0.0 and res0["hom_interior_far"] == 0.0


def test_paired_bootstrap_ci_and_wilcoxon():
    a = np.array([0.8, 0.82, 0.78, 0.85, 0.79, 0.81, 0.84, 0.80])
    b = np.array([0.5, 0.52, 0.49, 0.55, 0.48, 0.50, 0.53, 0.51])
    out = paired_bootstrap_ci_and_wilcoxon(a, b, n_boot=2000, seed=0)
    assert out["n_pairs"] == 8.0
    assert out["mean_diff"] > 0.25
    assert out["ci_lo"] > 0.25 and out["ci_hi"] < 0.35
    assert out["wilcoxon_p"] < 0.05

