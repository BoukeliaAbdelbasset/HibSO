"""V7 unit tests: Hazen vs Blom plotting positions, exact FEM-SPDE sampling covariance,
component-aware independence, applicability diagnostics, and B_train/BtB caching equivalence.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import norm
from shapely.geometry import Polygon

from hibso.gcie import (
    compute_applicability_diagnostics,
    run_refit_parametric_bootstrap,
    standardize_obs_and_loo,
)
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from hibso.null_models.anisotropic_gp import fit_aniso_gp_null
from hibso.null_models.fem_spde import (
    assemble_p1_mass_and_stiffness,
    build_anisotropy_tensor,
    fit_fem_spde_null,
    generate_fem_spde_surrogate,
)
from hibso.splines.evaluation import point_matrix


def test_hazen_vs_blom_plotting_positions_and_nonzero_p() -> None:
    rng = np.random.default_rng(0)
    B = 49
    jo = rng.normal(size=30)
    jn = rng.normal(size=(B, 30))
    z_h, zn_h = standardize_obs_and_loo(jo, jn, mode="normal_scores", seed=1, plotting_pos="hazen")
    z_b, zn_b = standardize_obs_and_loo(jo, jn, mode="normal_scores", seed=1, plotting_pos="blom")

    M = B + 1
    all_h = np.vstack([z_h[None, :], zn_h])
    all_b = np.vstack([z_b[None, :], zn_b])
    assert np.isclose(np.max(all_h), norm.ppf((M - 0.5) / M), atol=1e-6)
    assert np.isclose(np.max(all_b), norm.ppf((M - 0.375) / (M + 0.25)), atol=1e-6)
    assert np.all(np.isfinite(z_h)) and np.all(np.isfinite(zn_h))
    assert not np.allclose(z_h, z_b)
    # At finite M, Hazen tail (M-0.5)/M is strictly more extreme than Blom (M-0.375)/(M+0.25)
    assert np.max(all_h) > np.max(all_b)


def test_fem_spde_exact_sampling_covariance_equals_q_inv() -> None:
    """Verify K u = C^{1/2} z yields Cov(u) = (K^T C^{-1} K)^{-1} = Q^{-1} (NOT Q^{-2})."""
    mesh = triangulate_domain(Domain([Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])]), max_area=1.0 / 28.0, min_angle=25.0)
    H = build_anisotropy_tensor(theta=0.4, aspect=2.5, shrink_lam=0.1)
    C_mat, G_H = assemble_p1_mass_and_stiffness(mesh, H)
    kappa = 3.0
    K = (kappa * kappa * C_mat + G_H).tocsc()
    C_inv = sp.diags(1.0 / C_mat.diagonal(), format="csc")
    Q = (K.T @ C_inv @ K).tocsc()
    # Symmetry & SPD check
    assert np.max(np.abs((Q - Q.T).toarray())) < 1e-10
    eigs = np.linalg.eigvalsh(Q.toarray())
    assert float(eigs.min()) > 0.0

    # Exact theoretical covariance Q^{-1}
    Cov_true = np.linalg.solve(Q.toarray(), np.eye(mesh.n_verts, dtype=np.float64))
    lu = spla.splu(K)
    sqrt_c = np.sqrt(C_mat.diagonal())
    rng = np.random.default_rng(123)
    n_draws = 4000
    Z = rng.normal(size=(mesh.n_verts, n_draws))
    U = lu.solve(sqrt_c[:, None] * Z)
    Cov_emp = (U @ U.T) / n_draws
    rel_err = np.linalg.norm(Cov_emp - Cov_true, "fro") / np.linalg.norm(Cov_true, "fro")
    assert rel_err < 0.08, f"Empirical covariance deviates from Q^-1: rel_err={rel_err:.3f}"


def test_component_aware_fem_spde_zero_cross_component_corr() -> None:
    p1 = Polygon([(0.0, 0.0), (0.4, 0.0), (0.4, 1.0), (0.0, 1.0)])
    p2 = Polygon([(0.6, 0.0), (1.0, 0.0), (1.0, 1.0), (0.6, 1.0)])
    mesh = triangulate_domain(Domain([p1, p2]), max_area=1.0 / 60.0, min_angle=25.0)
    rng = np.random.default_rng(7)
    pts = []
    while len(pts) < 160:
        c = rng.uniform(0.02, 0.98, size=(400, 2))
        c = c[mesh.domain.contains(c)]
        pts.append(c)
        if sum(len(x) for x in pts) >= 160:
            break
    X = np.vstack(pts)[:160]
    Y = rng.normal(size=(len(X), 2))
    left = X[:, 0] < 0.45
    right = X[:, 0] > 0.55

    m_comp = fit_fem_spde_null(mesh, X, Y, seed=0, comp_aware=True, n_probes=4)
    assert m_comp.n_comp == 2
    means_l, means_r = [], []
    # Check pointwise cross-component correlation across 200 draws (comp-aware centering leaves zero mean on each)
    il = int(np.where(left)[0][0])
    ir = int(np.where(right)[0][0])
    for b in range(200):
        Ys = generate_fem_spde_surrogate(m_comp, seed=500 + b)
        means_l.append(float(Ys[il, 0]))
        means_r.append(float(Ys[ir, 0]))
    corr = abs(float(np.corrcoef(means_l, means_r)[0, 1]))
    assert corr < 0.22, f"Unexpected cross-component correlation: {corr:.3f}"


def test_btb_caching_exact_equivalence_and_applicability_and_refit() -> None:
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    h1 = [(0.35, 0.35), (0.65, 0.35), (0.65, 0.65), (0.35, 0.65)]
    mesh = triangulate_domain(Domain([Polygon(ext, [h1])]), max_area=1.0 / 80.0, min_angle=25.0)
    rng = np.random.default_rng(11)
    pts = []
    while sum(len(x) for x in pts) < 180:
        c = rng.uniform(0.02, 0.98, size=(500, 2))
        c = c[mesh.domain.contains(c)]
        pts.append(c)
    X = np.vstack(pts)[:180]
    Y = np.column_stack([
        np.sin(2.0 * np.pi * X[:, 0]) + rng.normal(0.0, 0.15, len(X)),
        np.cos(2.0 * np.pi * X[:, 1]) + rng.normal(0.0, 0.15, len(X)),
    ])
    cfg = HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=8e-3, alpha1=0.0, ridge=1e-6, max_iter=20)
    mod = HiBSOL1Model(mesh, cfg)
    f1 = mod.fit(X, Y)
    B_tr, _ = point_matrix(mesh, X, cfg.degree, snap=True)
    BtB = (B_tr.T @ B_tr).tocsc()
    f2 = mod.fit(X, Y, B_train=B_tr, BtB=BtB)
    assert np.allclose(f1.C, f2.C, atol=1e-12)
    assert np.allclose(f1.J0, f2.J0, atol=1e-12)

    ns = fit_aniso_gp_null(X, Y, seed=0)
    diag = compute_applicability_diagnostics(X, Y, ns)
    assert diag["status"] in {"ACCEPTABLE", "QUESTIONABLE", "OUTSIDE_DOMAIN"}

    # Refit-aware bootstrap returns non-zero MC p-values & separated outputs
    res = run_refit_parametric_bootstrap(mesh, X, Y, cfg, B=19, seed=3, refit_null=True, plotting_pos="hazen")
    assert res.statistical_evidence["p_edge_max_fwer"] >= 1.0 / 20.0
    assert res.statistical_evidence["p_cluster_global_fwer"] >= 1.0 / 20.0
    assert "raw_J0" in res.descriptive_evidence
    assert res.stability_evidence is None


def test_refit_bootstrap_no_double_noise_scale(monkeypatch) -> None:
    """Regression test: surrogate fits under cfg.noise_scale=True MUST NOT double-scale alpha0_eff."""
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    h1 = [(0.35, 0.35), (0.65, 0.35), (0.65, 0.65), (0.35, 0.65)]
    mesh = triangulate_domain(Domain([Polygon(ext, [h1])]), max_area=1.0 / 80.0, min_angle=25.0)
    rng = np.random.default_rng(21)
    pts = []
    while sum(len(x) for x in pts) < 160:
        c = rng.uniform(0.02, 0.98, size=(500, 2))
        pts.append(c[mesh.domain.contains(c)])
    X = np.vstack(pts)[:160]
    Y = (0.3 * np.sin(2.0 * np.pi * X[:, 0]) + rng.normal(0.0, 0.08, len(X)))[:, None]

    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, lam_bend=0.0, alpha0=0.06, alpha1=0.0, noise_scale=True, max_iter=10)
    fit_obs = HiBSOL1Model(mesh, cfg).fit(X, Y)
    expected_a0 = fit_obs.alpha0_eff.copy()

    seen_surr_a0 = []
    orig_fit = HiBSOL1Model.fit

    def _spy_fit(self, *args, **kwargs):
        out = orig_fit(self, *args, **kwargs)
        if kwargs.get("alpha0_edge") is not None:
            seen_surr_a0.append(out.alpha0_eff.copy())
        return out

    monkeypatch.setattr(HiBSOL1Model, "fit", _spy_fit)
    run_refit_parametric_bootstrap(mesh, X, Y, cfg, B=5, seed=5, refit_null=False, plotting_pos="hazen")
    assert len(seen_surr_a0) == 5
    for a0_s in seen_surr_a0:
        assert np.allclose(a0_s, expected_a0, rtol=0.0, atol=1e-12), "Surrogate alpha0_eff was double-scaled!"
