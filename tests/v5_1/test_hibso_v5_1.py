"""Comprehensive HiBSO v5.1 unit & statistical verification tests."""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon

from hibso.explainability.biological_attribution import audit_gene_set_overlap
from hibso.explainability.hard_constraint_solver import fit_constrained_hibso_l1
from hibso.gcie import (
    audit_mechanical_correlation_stages,
    by_min_surrogates_required,
    clopper_pearson_ci,
    compute_gcie_full,
    compute_loo_z_matrix,
    evaluate_geometry_three_models_cv,
)
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.interface_inference.geometry_conditioning import extract_edge_geometry_features
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from hibso.null_models.moran_spectral import generate_msr_surrogate, prepare_msr_basis
from hibso.null_models.null_validation import evaluate_null_fidelity


def _unit_cavity_mesh(max_area: float = 1.0 / 120.0):
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    hole = [(0.35, 0.35), (0.55, 0.35), (0.55, 0.55), (0.35, 0.55)]
    return triangulate_domain(Domain([Polygon(ext, [hole])]), max_area=max_area, min_angle=25.0)


@pytest.mark.parametrize("variant", ["singleton", "pair", "triplet"])
@pytest.mark.parametrize("detrend_mode", ["none", "linear", "smooth_spline"])
def test_msr_variants_and_detrend_preserve_spectrum_and_cov(variant: str, detrend_mode: str):
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 1, size=(160, 2))
    g1 = np.sin(2.0 * np.pi * X[:, 0]) + 0.1 * rng.normal(size=160)
    g2 = 0.8 * g1 + 0.2 * np.cos(2.0 * np.pi * X[:, 1]) + 0.1 * rng.normal(size=160)
    Y = np.column_stack([g1, g2])
    basis = prepare_msr_basis(X, Y, k_nn=8, n_modes=None, detrend=detrend_mode)
    Ys = generate_msr_surrogate(basis, Y, variant=variant, multivariate=True, seed=7)
    assert Ys.shape == Y.shape
    assert np.all(np.isfinite(Ys))
    fid = evaluate_null_fidelity(X, Y, Ys, W=basis.W, basis=basis)
    assert fid["moran_i_abs_err"] < 0.25
    assert fid["cov_frob_err"] < 0.25
    if detrend_mode == "none":
        # Exact full-spectrum orthogonal transformation preserves total variance to machine precision;
        # singleton preserves every individual mode energy exactly (pair/triplet mix within blocks).
        assert abs(fid["var_ratio"] - 1.0) < 1e-10
        if variant == "singleton":
            assert fid["spectrum_rel_err"] < 1e-10
    else:
        # Detrended residual norm is preserved exactly; total variance shifts modestly via trend cross-term
        base = basis.trend
        r_obs = np.linalg.norm(Y - base, axis=0)
        r_sur = np.linalg.norm(Ys - base, axis=0)
        assert np.allclose(r_obs, r_sur, rtol=1e-10)


def test_by_min_surrogates_and_clopper_pearson_exact():
    res = by_min_surrogates_required(1000, q=0.10, rank_k=1)
    assert res["min_surrogates_B"] > 70_000
    assert res["harmonic_c_m"] > 7.4
    lo, hi = clopper_pearson_ci(0, 20, alpha=0.05)
    assert lo == 0.0 and 0.10 < hi < 0.20
    lo2, hi2 = clopper_pearson_ci(20, 20, alpha=0.05)
    assert hi2 == 1.0 and 0.80 < lo2 < 0.90


def test_full_spectrum_msr_controls_smooth_gp_null_and_loo_is_finite():
    mesh = _unit_cavity_mesh(max_area=1.0 / 120.0)
    rng = np.random.default_rng(11)
    X = rng.uniform(0.02, 0.98, size=(320, 2))
    X = X[mesh.domain.contains(X)]
    # Smooth random Fourier feature GP NULL (previously broke truncated MSR!)
    wx, wy = rng.normal(0, 1.0 / 0.20, 60), rng.normal(0, 1.0 / 0.20, 60)
    ph = rng.uniform(0, 2.0 * np.pi, 60)
    z = np.sqrt(2.0 / 60.0) * (np.cos(X[:, 0:1] * wx + X[:, 1:2] * wy + ph) @ rng.normal(size=60))
    Y_gp = ((z - z.mean()) / z.std())[:, None]
    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, alpha0=0.06, noise_scale=True, max_iter=8)
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y_gp)
    res = compute_gcie_full(
        mesh, cfg, X, Y_gp, fit,
        null_family="msr_singleton", detrend_mode="linear",
        n_surrogates=29, tau_z=2.0, compute_null_persistence=True,
        max_persist_surr=9, freeze_alpha=True, seed=0,
    )
    Z_loo = compute_loo_z_matrix(res["J_null"])
    assert Z_loo.shape == res["J_null"].shape
    assert np.all(np.isfinite(Z_loo))
    edf = res["edge_df"]
    assert float((edf["p_emp"] <= 0.05).mean()) <= 0.10
    assert np.isfinite(res["persistence"]["life_ratio_gcie"])


def test_three_model_geometry_diagnostics_and_stages():
    mesh = _unit_cavity_mesh(max_area=1.0 / 100.0)
    rng = np.random.default_rng(3)
    X = rng.uniform(0.02, 0.98, size=(240, 2))
    X = X[mesh.domain.contains(X)]
    Y = (np.sin(np.pi * X[:, 0]) + 0.1 * rng.normal(size=len(X)))[:, None]
    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, alpha0=0.06, noise_scale=True, max_iter=6)
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y)
    gdf = extract_edge_geometry_features(mesh, X)
    res = evaluate_geometry_three_models_cv(gdf, fit.J0, n_splits=4, seed=0)
    assert all(k in res for k in ("r2_ridge", "r2_gam", "r2_gbm"))
    st = audit_mechanical_correlation_stages(
        fit.J0, np.zeros_like(fit.J0), np.random.default_rng(0).normal(size=len(fit.J0)),
        np.zeros(len(fit.J0), dtype=bool), res["pred_ridge"], perm_fit_J0=fit.J0,
    )
    assert "rho_geom_raw" in st and "rho_perm_cluster_sig" in st


def test_kkt_constrained_irls_exact_feasibility_and_overlap_audit():
    mesh = _unit_cavity_mesh(max_area=1.0 / 100.0)
    rng = np.random.default_rng(5)
    X = rng.uniform(0.02, 0.98, size=(240, 2))
    X = X[mesh.domain.contains(X)]
    Y = ((X[:, 0] >= 0.5).astype(float) + 0.04 * rng.normal(size=len(X)))[:, None]
    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, alpha0=0.06, noise_scale=True, max_iter=6)
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y)
    eidx = np.argsort(fit.J0)[::-1][:5]
    eidx_dup = np.concatenate([eidx, eidx[:2]])
    sol = fit_constrained_hibso_l1(fit, eidx_dup, mode="irls", max_iter=6)
    assert sol.constraint_rank < sol.raw_rows
    assert sol.primal_feasibility < 1e-10
    assert sol.kkt_stationarity < 1e-10

    _, ov = audit_gene_set_overlap({"a": ["G1", "G2"], "b": ["G2", "G3"], "c": ["G4"]})
    assert len(ov) == 1 and ov.iloc[0]["shared_genes"] == "G2"
