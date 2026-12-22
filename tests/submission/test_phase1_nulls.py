"""Phase 1 statistical & numerical regression tests (submission/nat-comp-sci)."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from hibso.gcie import run_cluster_permutation_inference, standardize_obs_and_loo
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from hibso.null_models.anisotropic_gp import fit_aniso_gp_null, generate_aniso_gp_surrogate
from hibso.null_models.moran_spectral import generate_msr_surrogate, prepare_msr_basis
from hibso.null_models.spde_conditional import calibrate_spde_factor_rayleigh, sample_spde_field


def _three_cavity_mesh(max_area: float = 1.0 / 220.0):
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    h1 = [(0.20, 0.20), (0.33, 0.20), (0.33, 0.34), (0.20, 0.34)]
    h2 = [(0.62, 0.18), (0.76, 0.18), (0.76, 0.31), (0.62, 0.31)]
    h3 = [(0.38, 0.62), (0.54, 0.62), (0.54, 0.76), (0.38, 0.76)]
    return triangulate_domain(Domain([Polygon(ext, [h1, h2, h3])]), max_area=max_area, min_angle=25.0)


def _sample_pts(mesh, n_target: int, seed: int = 0, uneven: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chunks, tot = [], 0
    while tot < n_target:
        cand = rng.uniform(0.01, 0.99, size=(max(n_target * 2, 1000), 2))
        cand = cand[mesh.domain.contains(cand)]
        if uneven and len(cand) > 0:
            prob = 0.25 + 0.75 * cand[:, 0]
            cand = cand[rng.uniform(size=len(cand)) < prob]
        chunks.append(cand)
        tot += len(cand)
    return np.vstack(chunks)[:n_target]


def _gp_field(X: np.ndarray, rng: np.random.Generator, ex: float = 0.18, ey: float = 0.18, sigma: float = 0.25) -> np.ndarray:
    n_rff = 90
    wx = rng.normal(0.0, 1.0 / ex, size=n_rff)
    wy = rng.normal(0.0, 1.0 / ey, size=n_rff)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=n_rff)
    z = np.sqrt(2.0 / n_rff) * (np.cos(X[:, 0:1] * wx + X[:, 1:2] * wy + ph) @ rng.normal(size=n_rff))
    return z / max(float(np.std(z)), 1e-12) * sigma


def _sigma_knn_mad(X: np.ndarray, Y: np.ndarray, k: int = 8) -> float:
    _, idxs = cKDTree(X).query(X, k=min(k + 1, len(X)))
    res = Y - np.mean(Y[idxs[:, 1:]], axis=1)
    mad = np.median(np.abs(res - np.median(res, axis=0, keepdims=True)), axis=0)
    return float(np.mean(1.482602218505602 * mad))


def test_aniso_gp_rff_large_n_1500_no_noise_explosion():
    mesh = _three_cavity_mesh(max_area=1.0 / 220.0)
    X = _sample_pts(mesh, 1500, seed=9150, uneven=True)
    rng = np.random.default_rng(1501)
    Y = _gp_field(X, rng, 0.18, 0.18, 0.25)[:, None]
    Y = (Y - Y.mean()) / max(float(Y.std()), 1e-6)

    gm = fit_aniso_gp_null(X, Y, seed=7)
    sig_obs = _sigma_knn_mad(X, Y)
    ratios = []
    for b in range(25):
        Yb = generate_aniso_gp_surrogate(gm, X, seed=1000 + b)
        assert Yb.shape == Y.shape and np.all(np.isfinite(Yb))
        ratios.append(_sigma_knn_mad(X, Yb) / sig_obs)
    mean_ratio = float(np.mean(ratios))
    assert 0.90 <= mean_ratio <= 1.10, f"Unexpected sigma_kNN ratio at N=1500: {mean_ratio:.4f}"


def test_aniso_gp_rff_additive_heteroscedastic_decomposition():
    mesh = _three_cavity_mesh(max_area=1.0 / 160.0)
    X = _sample_pts(mesh, 420, seed=4200, uneven=False)
    rng = np.random.default_rng(4201)
    sig_true = 0.04 + 0.22 * X[:, 0]
    Y = (0.4 * np.sin(np.pi * X[:, 0]) + sig_true * rng.normal(size=len(X)))[:, None]
    Y = (Y - Y.mean()) / max(float(Y.std()), 1e-6)

    gm = fit_aniso_gp_null(X, Y, seed=0)
    assert gm.env_applied is True
    assert gm.additive_het is True
    assert gm.sig_loc is not None and np.all(np.isfinite(gm.sig_loc))

    Yb = generate_aniso_gp_surrogate(gm, X, seed=123)
    assert Yb.shape == Y.shape and np.all(np.isfinite(Yb))
    # Surrogate noise variance on right half (x > 0.7) must exceed left half (x < 0.3)
    _, idx = cKDTree(X).query(X, k=7)
    loc_res = np.abs(Yb[:, 0] - np.mean(Yb[idx[:, 1:], 0], axis=1))
    assert float(np.median(loc_res[X[:, 0] > 0.7])) > 2.0 * float(np.median(loc_res[X[:, 0] < 0.3]))


def test_laplacian_basis_preserves_dirichlet_energy_and_projected_spde():
    import scipy.sparse as sp

    mesh = _three_cavity_mesh(max_area=1.0 / 160.0)
    X = _sample_pts(mesh, 360, seed=360, uneven=True)
    rng = np.random.default_rng(361)
    Y = _gp_field(X, rng, 0.20, 0.20, 0.25)[:, None]
    Y = (Y - Y.mean()) / max(float(Y.std()), 1e-6)

    b_lap = prepare_msr_basis(X, Y, k_nn=10, detrend="none", basis_type="laplacian", adaptive_envelope=False, seed=0)
    b_hwh = prepare_msr_basis(X, Y, k_nn=10, detrend="none", basis_type="hwh", adaptive_envelope=False, seed=0)
    deg = np.asarray(b_lap.W.sum(axis=1)).ravel()
    L = sp.diags(deg) - b_lap.W
    dir_obs = float(Y[:, 0] @ (L @ Y[:, 0]))

    ratios_lap, ratios_hwh = [], []
    for s in range(10):
        Yl = generate_msr_surrogate(b_lap, Y, variant="singleton", multivariate=True, seed=s)
        Yh = generate_msr_surrogate(b_hwh, Y, variant="singleton", multivariate=True, seed=s)
        ratios_lap.append(float(Yl[:, 0] @ (L @ Yl[:, 0])) / dir_obs)
        ratios_hwh.append(float(Yh[:, 0] @ (L @ Yh[:, 0])) / dir_obs)

    # Combinatorial Laplacian preserves Dirichlet energy identically (1.000x), whereas HWH inflates it
    assert abs(float(np.mean(ratios_lap)) - 1.0) < 1e-8
    assert float(np.mean(ratios_hwh)) > 1.3

    # Projected SPDE Rayleigh calibration matches target orthogonal Rayleigh quotient
    V_orth = b_lap.V[:, :40]
    target_ray = 1.2 * float(b_lap.evals[40])
    fac = calibrate_spde_factor_rayleigh(b_lap.W, target_rayleigh=target_ray, smooth_steps=2, V_orth=V_orth, seed=0)
    U = sample_spde_field(fac, n_channels=4, seed=1)
    U = U - V_orth @ (V_orth.T @ U)
    ray_emp = float(np.mean(np.sum(U * (L @ U), axis=0) / np.maximum(np.sum(U * U, axis=0), 1e-18)))
    assert np.isfinite(ray_emp) and 0.65 * target_ray <= ray_emp <= 1.45 * target_ray


def test_pooled_normal_scores_exact_centering_and_edge_fwer():
    rng = np.random.default_rng(2026)
    B, E = 199, 250
    fwer_hits = 0
    means = []
    for r in range(50):
        # Right-skewed chi-square(2) exchangeable null jumps (previously shifted Z > +0.6 under raw MAD)
        all_j = rng.chisquare(df=2, size=(B + 1, E))
        zo, zn = standardize_obs_and_loo(all_j[0], all_j[1:], mode="normal_scores", seed=r)
        assert zo.shape == (E,) and zn.shape == (B, E)
        assert np.all(np.isfinite(zo)) and np.all(np.isfinite(zn))
        # Exact identical support ceiling for observed and surrogate normal scores
        assert np.max(zo) <= np.max(zn) + 1e-12
        means.append(float(np.mean(zo)))
        p_efw = (1.0 + np.sum(np.max(zn, axis=1) >= float(np.max(zo)))) / (B + 1.0)
        fwer_hits += int(p_efw <= 0.05)

    assert abs(float(np.mean(means))) < 0.05
    assert fwer_hits / 50.0 <= 0.10


def test_step33_cluster_power_regression():
    mesh = _three_cavity_mesh(max_area=1.0 / 220.0)
    rng = np.random.default_rng(7043)
    X = _sample_pts(mesh, 520, seed=7043, uneven=True)
    th = np.deg2rad(33.0)
    s = np.cos(th) * (X[:, 0] - 0.5) + np.sin(th) * (X[:, 1] - 0.5)
    f = 1.0 * (s >= 0.0).astype(float) + 0.20 * np.sin(2.0 * np.pi * X[:, 0]) + _gp_field(X, rng, 0.22, 0.22, 0.04)
    Y = (f + rng.normal(0.0, 0.08, len(X)))[:, None]
    Y = (Y - Y.mean()) / max(float(Y.std()), 1e-6)

    cfg = HiBSOL1Config(degree=1, lam_grad=2.5e-3, alpha0=0.06, noise_scale=True, max_iter=8)
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y)
    gm = fit_aniso_gp_null(X, Y, seed=0)

    cfgs = HiBSOL1Config(**cfg.to_dict())
    cfgs.noise_scale = False
    cfgs.alpha0 = float(np.median(fit.alpha0_eff))
    cfgs.alpha1 = float(np.median(fit.alpha1_eff))
    cfgs.max_iter = cfg.max_iter
    mod = HiBSOL1Model(mesh, cfgs, ops=fit.ops)
    j_obs = mod.fit(X, Y, B_train=fit.obs.B).J0

    B = 99
    J_null = np.array([
        mod.fit(X, generate_aniso_gp_surrogate(gm, X, seed=1009 + b), B_train=fit.obs.B).J0
        for b in range(B)
    ])
    zo, zl = standardize_obs_and_loo(j_obs, J_null, mode="normal_scores", seed=0)
    p_emp = (1.0 + np.sum(J_null >= j_obs[None, :], axis=0)) / (B + 1.0)
    cdf, _, _ = run_cluster_permutation_inference(mesh, j_obs, J_null, tau_z=2.0, Z_obs=zo, Z_loo=zl, standardize="normal_scores")

    assert len(cdf) > 0 and float(cdf["p_fwer_cluster"].min()) <= 0.05
    mid = mesh.midpoints[mesh.interior]
    is_bdy = np.abs(np.cos(th) * (mid[:, 0] - 0.5) + np.sin(th) * (mid[:, 1] - 0.5)) <= 0.045
    assert float((p_emp[~is_bdy] <= 0.05).mean()) <= 0.05

