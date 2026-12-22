"""Unit and mathematical verification tests for HiBSO v3 modules."""
from __future__ import annotations

import numpy as np

from hibso.evaluation.synthetic import make_case
from hibso.models.conformal import conformalize_intervals, evaluate_intervals
from hibso.models.hibso_adaptive import HiBSOAdaptModel, HiBSOCutModel
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from hibso.models.noise_estimators import estimate_noise_knn_mad, estimate_noise_pilot_mad


def _rotated_step_field(X: np.ndarray, theta_deg: float, jump: float = 1.0) -> np.ndarray:
    th = np.deg2rad(theta_deg)
    s = np.cos(th) * (X[:, 0] - 0.5) + np.sin(th) * (X[:, 1] - 0.5)
    return jump * (s >= 0.0).astype(np.float64) + 0.15 * np.sin(2 * np.pi * X[:, 0]) * np.cos(2 * np.pi * X[:, 1])


def test_hibso_adapt_and_cut_improve_unaligned_step():
    case = make_case("holes", "smooth", seed=0, n_obs=1800, sigma=0.04, n_tri=280)
    rng = np.random.default_rng(7)
    y_true = _rotated_step_field(case.X, theta_deg=37.0, jump=1.0)
    y_obs = y_true + rng.normal(0.0, 0.04, size=len(y_true))

    cfg = HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=0.04, alpha1=0.0, noise_scale=True, max_iter=12)
    base = HiBSOL1Model(case.mesh, cfg).fit(case.X, y_obs[:, None])
    adapt = HiBSOAdaptModel(case.mesh, cfg, n_adapt=2, refine_frac=0.20, max_tris=4000).fit(case.X, y_obs[:, None])
    cut = HiBSOCutModel(case.mesh, cfg, n_rounds=2, top_edge_frac=0.18).fit(case.X, y_obs[:, None])

    # Evaluate on independent uniform interior grid (not biased toward initial mesh centroids)
    gx, gy = np.meshgrid(np.linspace(0.05, 1.05, 70), np.linspace(0.05, 1.05, 70))
    g_pts = np.column_stack([gx.ravel(), gy.ravel()])
    g_pts = g_pts[case.domain.contains(g_pts)]
    g_true = _rotated_step_field(g_pts, theta_deg=37.0, jump=1.0)
    pb, okb = base.predict(g_pts)
    pa, oka = adapt.predict(g_pts)
    pc, okc = cut.predict(g_pts)
    rmse_base = float(np.sqrt(np.mean((pb[okb, 0] - g_true[okb]) ** 2)))
    rmse_adapt = float(np.sqrt(np.mean((pa[oka, 0] - g_true[oka]) ** 2)))
    rmse_cut = float(np.sqrt(np.mean((pc[okc, 0] - g_true[okc]) ** 2)))

    assert np.all(np.isfinite(adapt.C)) and np.all(np.isfinite(cut.C))
    assert adapt.mesh.n_tris > case.mesh.n_tris
    assert cut.mesh.n_tris > case.mesh.n_tris
    assert len(adapt.mesh.boundary) >= len(case.mesh.boundary)
    # Conforming refinement or edge-split must maintain positive triangle areas
    assert np.min(adapt.mesh.areas) > 0 and np.min(cut.mesh.areas) > 0
    # Adaptive interface-conforming remeshing should substantially beat the coarse fixed mesh
    assert rmse_adapt < rmse_base
    assert min(rmse_adapt, rmse_cut) < rmse_base


def test_pilot_mad_less_biased_on_steep_smooth_ramp():
    case = make_case("holes", "smooth", seed=1, n_obs=900, sigma=0.02, n_tri=200)
    rng = np.random.default_rng(1)
    sigma_true = 0.02
    # Very steep smooth linear ramp: nearest-neighbor differences confuse slope with noise
    y_ramp = 8.0 * case.X[:, 0] + 6.0 * case.X[:, 1] + rng.normal(0.0, sigma_true, size=len(case.X))
    s_knn = float(np.sqrt(estimate_noise_knn_mad(case.X, y_ramp)[0]))
    s_pil = float(np.sqrt(estimate_noise_pilot_mad(case.mesh, case.X, y_ramp, degree=1)[0]))
    assert s_pil < s_knn
    assert abs(s_pil - sigma_true) < abs(s_knn - sigma_true)


def test_split_conformal_achieves_nominal_coverage():
    rng = np.random.default_rng(42)
    # Heavy-tailed Student-t(3) noise where naive Gaussian 90% interval under-covers
    y_cal = rng.standard_t(df=3, size=400)
    y_test = rng.standard_t(df=3, size=600)
    mu_cal = np.zeros_like(y_cal)
    sd_cal = np.ones_like(y_cal)
    mu_test = np.zeros_like(y_test)
    sd_test = np.ones_like(y_test)
    cal = conformalize_intervals(y_cal, mu_cal, sd_cal, mu_test, sd_test, alpha=0.10)
    stats = evaluate_intervals(y_test, cal["lo"], cal["hi"], mu_test, sd_test, alpha=0.10)
    assert stats["coverage"] >= 0.87
    assert np.isfinite(stats["crps"]) and np.isfinite(stats["winkler"])
    assert cal["q_hat"] > 1.645
