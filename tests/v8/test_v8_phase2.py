"""Unit tests for HiBSO V8 Phase 2 (Tasks 2.1, 2.2, 2.3)."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from hibso.gcie import (
    compute_mesh_tfce,
    ebh_reject,
    run_mesh_tfce_and_ebh,
    run_selective_adaptive_refit,
)
from hibso.gcie.cluster_inference import _build_edge_adjacency
from hibso.gcie.tfce_ebh import _adj_to_csr
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.models import HiBSOL1Config
from hibso.null_models import (
    fit_aniso_gp_null,
    fit_nonstationary_fem_spde_null,
    generate_nonstationary_fem_spde_surrogate,
)


def _make_domain_mesh(max_area: float = 1.0 / 90.0):
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    hole = [(0.42, 0.42), (0.58, 0.42), (0.58, 0.58), (0.42, 0.58)]
    return triangulate_domain(Domain([Polygon(ext, [hole])]), max_area=max_area, min_angle=25.0)


def _sample_pts(mesh, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = []
    tot = 0
    while tot < n:
        c = rng.uniform(0.02, 0.98, size=(max(n * 2, 600), 2))
        c = c[mesh.domain.contains(c)]
        pts.append(c)
        tot += len(c)
    return np.vstack(pts)[:n].astype(np.float64)


def test_mesh_tfce_monotonicity_and_ebh_validity():
    mesh = _make_domain_mesh(1.0 / 60.0)
    adj = _build_edge_adjacency(mesh)
    indptr, indices = _adj_to_csr(adj)
    ell = mesh.lengths[mesh.interior].astype(np.float64)
    ne = len(ell)

    z_lo = np.full(ne, 1.2)
    z_hi = np.full(ne, 2.4)
    t_lo = compute_mesh_tfce(z_lo, ell, indptr, indices)
    t_hi = compute_mesh_tfce(z_hi, ell, indptr, indices)
    assert np.all(t_hi > t_lo)
    assert np.all(compute_mesh_tfce(np.full(ne, 0.1), ell, indptr, indices) == 0.0)

    # e-BH exact step-up checks
    assert not np.any(ebh_reject(np.array([1.0, 2.0, 5.0]), q=0.05))
    # m=4, q=0.05 -> k=1 needs 80, k=2 needs 40
    mask = ebh_reject(np.array([45.0, 42.0, 0.5, 0.1]), q=0.05)
    assert np.array_equal(mask, np.array([True, True, False, False]))

    # End-to-end TFCE + e-BH on synthetic jump vector
    rng = np.random.default_rng(7)
    J_null = rng.uniform(0.1, 0.4, size=(49, ne))
    J_obs = rng.uniform(0.1, 0.4, size=ne)
    J_obs[:8] = 1.5
    out = run_mesh_tfce_and_ebh(mesh, J_obs, J_null, seed=7, adj=adj)
    assert np.all(np.isfinite(out["tfce_obs"]))
    assert 0.0 < out["global_fwer_p"] <= 1.0
    assert out["fwer_mask"].shape == (ne,)
    assert out["ebh_mask"].shape == (ne,)


def test_v8_robust_student_t_df_and_extreme_snr_nugget():
    mesh = _make_domain_mesh(1.0 / 90.0)
    X = _sample_pts(mesh, 400, seed=11)
    rng = np.random.default_rng(12)

    # Heavy-tailed Student-t3 residuals
    Y_t3 = np.column_stack([
        np.sin(2.0 * np.pi * X[:, 0]) + rng.standard_t(3.0, len(X)) * 0.15,
        np.cos(2.0 * np.pi * X[:, 1]) + rng.standard_t(3.0, len(X)) * 0.15,
    ])
    m_t3 = fit_aniso_gp_null(X, Y_t3, seed=0, v8_robust=True)
    assert 2.2 <= m_t3.nu_hat <= 7.0, f"Expected nu_hat near 3, got {m_t3.nu_hat}"

    # Pure Gaussian noise on smooth field
    Y_g = np.column_stack([
        np.sin(2.0 * np.pi * X[:, 0]) + rng.normal(0.0, 0.15, len(X)),
        np.cos(2.0 * np.pi * X[:, 1]) + rng.normal(0.0, 0.15, len(X)),
    ])
    m_g = fit_aniso_gp_null(X, Y_g, seed=0, v8_robust=True)
    assert m_g.nu_hat >= 12.0, f"Expected high nu_hat for Gaussian, got {m_g.nu_hat}"

    # Extreme-SNR step: Delta=1.5, sigma=0.03 -> flat-region EB nugget floor must stay > 0
    step = (X[:, 0] >= 0.5).astype(float)
    Y_ext = (1.5 * step + rng.normal(0.0, 0.03, len(X)))[:, None]
    m_ext = fit_aniso_gp_null(X, Y_ext, seed=0, v8_robust=True)
    assert m_ext.nugget_frac > 0.0


def test_nonstationary_fem_spde_disconnected_components():
    poly1 = Polygon([(0.0, 0.0), (0.4, 0.0), (0.4, 1.0), (0.0, 1.0)])
    poly2 = Polygon([(0.6, 0.0), (1.0, 0.0), (1.0, 1.0), (0.6, 1.0)])
    mesh = triangulate_domain(Domain([poly1, poly2]), max_area=1.0 / 80.0, min_angle=25.0)
    X = _sample_pts(mesh, 260, seed=21)
    rng = np.random.default_rng(22)
    Y = np.column_stack([
        np.sin(2.0 * np.pi * X[:, 0]) + rng.normal(0.0, 0.1, len(X)),
        np.cos(2.0 * np.pi * X[:, 1]) + rng.normal(0.0, 0.1, len(X)),
    ])
    mod = fit_nonstationary_fem_spde_null(mesh, X, Y, seed=0, comp_aware=True, n_probes=3)
    assert mod.n_comp == 2

    c1 = X[:, 0] < 0.5
    c2 = X[:, 0] > 0.5
    s1, s2 = [], []
    for b in range(200):
        ys = generate_nonstationary_fem_spde_surrogate(mod, seed=100 + b)
        assert np.all(np.isfinite(ys))
        s1.append(float(np.mean(ys[c1, 0])))
        s2.append(float(np.mean(ys[c2, 0])))
    r = float(np.corrcoef(s1, s2)[0, 1])
    assert abs(r) < 0.25, f"Disconnected components leaked correlation r={r:.4f}"


def test_selective_adaptive_refit_trigger_logic():
    mesh = _make_domain_mesh(1.0 / 50.0)
    X = _sample_pts(mesh, 220, seed=31)
    rng = np.random.default_rng(32)
    Y = np.column_stack([
        np.sin(2.0 * np.pi * X[:, 0]) + rng.normal(0.0, 0.15, len(X)),
        np.cos(2.0 * np.pi * X[:, 1]) + rng.normal(0.0, 0.15, len(X)),
    ])
    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, lam_bend=0.0, alpha0=0.06, alpha1=0.0, noise_scale=True, max_iter=10)

    # Empty trigger window => never triggers stage 2
    r_no = run_selective_adaptive_refit(mesh, X, Y, cfg, seed=0, b_stage1=19, b_stage2=19, trigger_lo=0.9, trigger_hi=0.8)
    assert r_no.statistical_evidence["adaptive_triggered"] is False

    # Full trigger window => always triggers stage 2 refit
    r_yes = run_selective_adaptive_refit(mesh, X, Y, cfg, seed=0, b_stage1=19, b_stage2=19, trigger_lo=0.0, trigger_hi=1.0)
    assert r_yes.statistical_evidence["adaptive_triggered"] is True
    assert r_yes.statistical_evidence["refit_null"] is True

