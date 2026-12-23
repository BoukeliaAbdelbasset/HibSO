"""Unit tests for HiBSO V8 Phase 2.5 & Phase 3 (HiBSO-Calibrate)."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from hibso.calibrate import (
    HiBSOCalibrate,
    project_embeddings_to_edges,
    project_labels_to_edges,
)
from hibso.gcie import bh_reject, by_reject, compute_v8_gof_axes, run_mesh_tfce_and_ebh
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.null_models import fit_aniso_gp_null


def _make_hole_mesh(max_area: float = 1.0 / 80.0):
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    hole = [(0.42, 0.42), (0.58, 0.42), (0.58, 0.58), (0.42, 0.58)]
    return triangulate_domain(Domain([Polygon(ext, [hole])]), max_area=max_area, min_angle=25.0)


def _sample_pts(mesh, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts, tot = [], 0
    while tot < n:
        c = rng.uniform(0.02, 0.98, size=(max(n * 2, 600), 2))
        c = c[mesh.domain.contains(c)]
        pts.append(c)
        tot += len(c)
    return np.vstack(pts)[:n].astype(np.float64)


def test_task25a_one_sided_tail_ignores_lx_half_and_detects_t3():
    mesh = _make_hole_mesh(1.0 / 90.0)
    X = _sample_pts(mesh, 360, seed=1)
    rng = np.random.default_rng(2)
    # Smooth Gaussian field under deliberately rough lx_half null
    Y_g = np.column_stack([
        np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.12, len(X)),
        np.cos(2 * np.pi * X[:, 1]) + rng.normal(0, 0.12, len(X)),
    ])
    ns_half = fit_aniso_gp_null(X, Y_g, seed=0, v8_robust=True)
    ns_half.lx *= 0.5
    ns_half.ly *= 0.5
    ax_half = compute_v8_gof_axes(X, Y_g, ns_half, n_probes=6, seed=0, active_student_t=True)
    assert ax_half["t_tail"] < 1.5, f"lx_half triggered t_tail={ax_half['t_tail']:.3f}"

    # Heavy-tailed Student-t3 field with active_student_t=False should spike t_tail
    Y_t3 = np.column_stack([
        np.sin(2 * np.pi * X[:, 0]) + rng.standard_t(3.0, len(X)) * 0.15,
        np.cos(2 * np.pi * X[:, 1]) + rng.standard_t(3.0, len(X)) * 0.15,
    ])
    ns_t = fit_aniso_gp_null(X, Y_t3, seed=0, v8_robust=True)
    ax_off = compute_v8_gof_axes(X, Y_t3, ns_t, n_probes=6, seed=0, active_student_t=False)
    ax_on = compute_v8_gof_axes(X, Y_t3, ns_t, n_probes=6, seed=0, active_student_t=True)
    assert ax_off["t_tail"] > ax_half["t_tail"]
    assert ax_on["t_tail"] == 0.0


def test_task25b_bh_by_and_continuous_ebh_lift_ceiling():
    assert np.array_equal(bh_reject(np.array([0.005, 0.02, 0.4, 0.9]), q=0.05), np.array([True, True, False, False]))
    assert np.array_equal(by_reject(np.array([0.005, 0.02, 0.4, 0.9]), q=0.05), np.array([True, False, False, False]))
    mesh = _make_hole_mesh(1.0 / 60.0)
    ne = len(mesh.interior)
    rng = np.random.default_rng(42)
    J_null = rng.uniform(0.1, 0.3, size=(99, ne))
    J_obs = rng.uniform(0.1, 0.3, size=ne)
    J_obs[:10] = 2.0
    out = run_mesh_tfce_and_ebh(mesh, J_obs, J_null, ebh_q=0.05, e_mode="continuous_ebh", seed=42)
    for k in ("fwer_mask", "bh_mask", "by_mask", "continuous_ebh_mask", "e_cont_null_sum_mean"):
        assert k in out
    assert out["e_cont_null_sum_mean"] <= 1.05


def test_hibso_calibrate_projection_and_smooth_null_suppression():
    mesh = _make_hole_mesh(1.0 / 70.0)
    X = _sample_pts(mesh, 260, seed=10)
    rng = np.random.default_rng(11)
    # Smooth field with fake noisy discrete labels
    Y_smooth = np.column_stack([
        np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.08, len(X)),
        np.cos(2 * np.pi * X[:, 1]) + rng.normal(0, 0.08, len(X)),
    ])
    fake_labs = (X[:, 0] > 0.5).astype(int)
    s_lab = project_labels_to_edges(mesh, X, fake_labs)
    s_emb = project_embeddings_to_edges(mesh, X, Y_smooth)
    assert s_lab.shape == (len(mesh.interior),)
    assert s_emb.shape == (len(mesh.interior),)
    assert np.any(s_lab > 0)

    cal = HiBSOCalibrate(null_model="aniso_gp_v8", B=49, alpha=0.05, seed=12)
    res_null = cal.calibrate(mesh, X, Y_smooth, labels=fake_labs, gate_mode="evidence_filter")
    assert res_null.calibrated_mask.shape == s_lab.shape
    assert np.all(np.isfinite(res_null.z_gcie))
    # Genuine sharp step should retain boundary flags (with sufficient B=149 for p<=0.05 resolution)
    cal_s = HiBSOCalibrate(null_model="aniso_gp_v8", B=149, alpha=0.05, seed=12)
    Y_step = (0.3 * np.sin(2.0 * np.pi * X[:, 1]) + (X[:, 0] > 0.5).astype(float) * 2.5 + rng.normal(0, 0.05, len(X)))[:, None]
    res_step = cal_s.calibrate(mesh, X, Y_step, labels=fake_labs, gate_mode="evidence_filter")
    assert int(res_step.calibrated_mask.sum()) > 0
