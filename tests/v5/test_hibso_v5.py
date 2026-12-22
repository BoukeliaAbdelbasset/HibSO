"""Automated tests for HiBSO v5: null models, GCIE, exact KKT solver, regions, persistence & attribution."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from hibso.biomarkers.biological_signatures import CANONICAL_PATHWAYS, DEFAULT_MODEL_PATHWAYS
from hibso.explainability import (
    audit_gene_set_overlap,
    compute_three_type_biological_attribution,
    evaluate_region_counterfactuals,
    fit_constrained_hibso_l1,
    generate_matched_control_regions,
    solve_kkt_equality,
)
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.interface_inference import (
    GEOM_FEATURE_COLS,
    benjamini_hochberg,
    benjamini_yekutieli,
    compute_edge_persistence,
    compute_null_calibrated_evidence,
    evaluate_geometry_only_baseline,
    extract_edge_geometry_features,
    extract_interface_regions,
)
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from hibso.null_models import (
    evaluate_null_fidelity,
    fit_conditional_simulator,
    fit_residual_bootstrap,
    generate_conditional_surrogate,
    generate_msr_surrogate,
    generate_residual_bootstrap_surrogate,
    generate_restricted_permutation,
    prepare_msr_basis,
)


def _mesh_with_hole(max_area: float = 1.0 / 180):
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    hole = [(0.42, 0.42), (0.58, 0.42), (0.58, 0.58), (0.42, 0.58)]
    return triangulate_domain(Domain([Polygon(ext, [hole])]), max_area=max_area, min_angle=25.0)


def test_null_models_fidelity_and_determinism():
    mesh = _mesh_with_hole()
    rng = np.random.default_rng(0)
    pts = rng.uniform(0.02, 0.98, size=(600, 2))
    pts = pts[mesh.domain.contains(pts)]
    # Smooth correlated 2-channel field with strong spatial autocorrelation
    f0 = np.sin(2.0 * np.pi * pts[:, 0]) + 0.5 * np.cos(2.0 * np.pi * pts[:, 1])
    f1 = 0.8 * f0 + 0.3 * pts[:, 1]
    Y = np.column_stack([f0, f1]) + rng.normal(0.0, 0.08, size=(len(pts), 2))

    # Null A: MSR pair multivariate
    basis = prepare_msr_basis(pts, Y, k_nn=10, n_modes=30, detrend=True)
    s1 = generate_msr_surrogate(basis, Y, variant="pair", multivariate=True, seed=7)
    s2 = generate_msr_surrogate(basis, Y, variant="pair", multivariate=True, seed=7)
    assert np.allclose(s1, s2)
    fid_msr = evaluate_null_fidelity(pts, Y, s1, W=basis.W)
    assert fid_msr["moran_i_abs_err"] < 0.25
    assert fid_msr["cov_frob_err"] < 0.20

    # Null B: Restricted density permutation preserves exact marginals & cross-gene cov
    sb = generate_restricted_permutation(pts, Y, n_strata=4, mode="density", seed=9)
    fid_b = evaluate_null_fidelity(pts, Y, sb, W=basis.W)
    assert fid_b["ks_stat_mean"] < 1e-12
    assert fid_b["cov_frob_err"] < 1e-12

    # Null C: Conditional simulation
    csim = fit_conditional_simulator(mesh, pts, Y, degree=1, lam_grad=1e-2, n_landmarks=80, seed=3)
    sc = generate_conditional_surrogate(csim, seed=11)
    assert sc.shape == Y.shape and np.all(np.isfinite(sc))
    fid_c = evaluate_null_fidelity(pts, Y, sc, W=basis.W)
    assert fid_c["moran_i_surr"] > 0.30

    # Null D: Residual bootstrap
    rboot = fit_residual_bootstrap(mesh, pts, Y, degree=1, lam_grad=1e-2, n_grid=3)
    sd = generate_residual_bootstrap_surrogate(rboot, seed=13)
    assert sd.shape == Y.shape and np.all(np.isfinite(sd))


def test_exact_kkt_solver_feasibility_and_rank_deficiency():
    mesh = _mesh_with_hole()
    rng = np.random.default_rng(1)
    X = rng.uniform(0.02, 0.98, size=(550, 2))
    X = X[mesh.domain.contains(X)]
    Y = (np.where(X[:, 0] > 0.5, 1.0, 0.0) + rng.normal(0.0, 0.05, size=len(X)))[:, None]
    cfg = HiBSOL1Config(degree=1, lam_grad=2e-3, alpha0=0.05, max_iter=10)
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y)

    # Pick ALL edges incident to one vertex -> includes closed-loop linear dependency risk!
    top_e = np.argsort(fit.J0)[::-1][:10]
    sol_fix = fit_constrained_hibso_l1(fit, top_e, mode="fixed_hessian")
    assert sol_fix.primal_feasibility < 1e-10
    assert sol_fix.kkt_stationarity < 1e-10
    assert sol_fix.constraint_rank <= sol_fix.raw_rows

    # Test explicitly duplicated rows (rank-deficient U_R)
    H0 = fit.ops.J.H0.tocsr()
    nq = fit.ops.J.nq
    import scipy.sparse as sp
    rows = np.concatenate([np.arange(int(e) * nq, (int(e) + 1) * nq) for e in top_e[:4]])
    U_dup = sp.vstack([H0[rows], H0[rows]]).tocsr()
    b = fit.final_matrix @ fit.C
    sol_dup = solve_kkt_equality(fit.final_matrix.tocsc(), b, U_dup, C_free=fit.C)
    assert sol_dup.constraint_rank < sol_dup.raw_rows
    assert sol_dup.primal_feasibility < 1e-10
    assert sol_dup.kkt_stationarity < 1e-10

    # Full constrained Charbonnier IRLS preserves exact hard continuity U_R C = 0
    sol_irls = fit_constrained_hibso_l1(fit, top_e, mode="irls", max_iter=6)
    assert sol_irls.primal_feasibility < 1e-10
    assert sol_irls.kkt_stationarity < 1e-10


def test_geometry_regions_persistence_and_matched_controls():
    mesh = _mesh_with_hole(1.0 / 220)
    rng = np.random.default_rng(5)
    X_tr = rng.uniform(0.02, 0.98, size=(1000, 2))
    X_tr = X_tr[mesh.domain.contains(X_tr)]
    th = np.deg2rad(33.0)
    s_tr = np.cos(th) * (X_tr[:, 0] - 0.5) + np.sin(th) * (X_tr[:, 1] - 0.5)
    Y_tr = (np.where(s_tr >= 0.0, 1.2, 0.0) + rng.normal(0.0, 0.05, size=len(X_tr)))[:, None]

    X_va = rng.uniform(0.02, 0.98, size=(700, 2))
    X_va = X_va[mesh.domain.contains(X_va)]
    s_va = np.cos(th) * (X_va[:, 0] - 0.5) + np.sin(th) * (X_va[:, 1] - 0.5)
    Y_va = (np.where(s_va >= 0.0, 1.2, 0.0) + rng.normal(0.0, 0.05, size=len(X_va)))[:, None]

    cfg = HiBSOL1Config(degree=1, lam_grad=2e-3, alpha0=0.06, noise_scale=True, max_iter=12)
    fit = HiBSOL1Model(mesh, cfg).fit(X_tr, Y_tr)

    geom_df = extract_edge_geometry_features(mesh, X_tr)
    assert all(c in geom_df.columns for c in GEOM_FEATURE_COLS)
    g_base = evaluate_geometry_only_baseline(geom_df, fit.J0, n_splits=4, seed=0)
    assert np.isfinite(g_base["r2_ridge"]) and np.isfinite(g_base["r2_gbm"])

    # Persistence filtration
    filt_df, bar_df = compute_edge_persistence(mesh, fit.J0, n_thresholds=12)
    assert len(filt_df) == 12 and len(bar_df) >= 1

    # Connected candidate regions vs matched geometric controls
    regs = extract_interface_regions(mesh, fit.J0, top_frac=0.10, min_edges=3, max_regions=4)
    assert len(regs) >= 1
    ctrls, m_df = generate_matched_control_regions(mesh, geom_df, regs, fit.J0, n_controls_per_region=2, seed=0)
    assert len(ctrls) >= 1 and len(m_df) == len(ctrls)

    rcf = evaluate_region_counterfactuals(fit, regs, X_va, Y_va, mode="irls", max_iter=5, region_role="candidate")
    ccf = evaluate_region_counterfactuals(fit, ctrls, X_va, Y_va, mode="irls", max_iter=5, region_role="matched_control")
    assert rcf["primal_feasibility"].max() < 1e-10
    assert rcf["delta_R_local"].mean() > ccf["delta_R_local"].mean() + 0.01


def test_gcie_fdr_and_biological_attribution_overlap():
    # BH <= BY always
    p = np.array([0.005, 0.02, 0.03, 0.4, 0.8])
    assert np.all(benjamini_hochberg(p) <= benjamini_yekutieli(p) + 1e-12)

    # Canonical pathways DO share VIM, FN1, TREM2; DEFAULT_MODEL_PATHWAYS are pairwise disjoint
    is_disj_all, ov_all = audit_gene_set_overlap(CANONICAL_PATHWAYS)
    assert not is_disj_all and "VIM" in ",".join(ov_all["shared_genes"])
    mod_sets = {k: CANONICAL_PATHWAYS[k] for k in DEFAULT_MODEL_PATHWAYS}
    is_disj_mod, ov_mod = audit_gene_set_overlap(mod_sets)
    assert is_disj_mod and len(ov_mod) == 0

    # GCIE smoke check
    mesh = _mesh_with_hole()
    rng = np.random.default_rng(21)
    X = rng.uniform(0.02, 0.98, size=(400, 2))
    X = X[mesh.domain.contains(X)]
    Y = np.column_stack([np.where(X[:, 0] > 0.5, 1.0, 0.0), 0.2 * X[:, 1]]) + rng.normal(0.0, 0.05, size=(len(X), 2))
    cfg = HiBSOL1Config(degree=1, lam_grad=2e-3, alpha0=0.05, max_iter=8)
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y)
    gcie_df, jmat = compute_null_calibrated_evidence(mesh, cfg, X, Y, fit, null_family="conditional_sim", n_surrogates=9, seed=0)
    assert jmat.shape == (9, fit.ops.n_edges)
    assert gcie_df["p_emp"].min() >= 0.1 - 1e-12
    assert gcie_df["q_by"].between(0.0, 1.0).all()

    # Three-type biological attribution
    ba = compute_three_type_biological_attribution(fit, X, Y, X, Y, channel_names=["step_ch", "smooth_ch"])
    assert len(ba) == 2 and abs(ba["type1_jump_energy_frac"].sum() - 1.0) < 1e-6
    assert ba.loc[ba["group"] == "step_ch", "type1_jump_energy_frac"].iloc[0] > 0.85
    assert ba["type3_external_status"].eq("DEFER_no_local_pathology_mask").all()

