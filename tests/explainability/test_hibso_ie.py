"""Unit & scientific-sanity tests for HiBSO-IE (explainability) and LSCP (calibration)."""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Polygon

from hibso.calibration import evaluate_spatial_coverage, lscp_intervals
from hibso.explainability import (
    compute_counterfactual_necessity,
    compute_edge_evidence,
    compute_group_attribution,
    evaluate_deletion_insertion,
    evaluate_randomization_checks,
    explain_model,
)
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.models.conformal import conformalize_intervals
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model


def _unit_square_mesh(target_tris: int = 240, aligned: bool = False):
    poly = Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    dom = Domain([poly])
    max_area = 1.0 / target_tris
    segs = np.array([[[0.5, 0.0], [0.5, 1.0]]]) if aligned else None
    return triangulate_domain(dom, max_area=max_area, min_angle=25.0, constraint_segments=segs)


def _sample_step_field(n: int = 500, noise: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.02, 0.98, size=(n, 2))
    # Sharp vertical step along x = 0.5 in channels 0 and 1; channel 2 is pure noise/smooth
    y0 = np.where(X[:, 0] > 0.5, 1.5, -1.5) + rng.normal(0.0, noise, size=n)
    y1 = np.where(X[:, 0] > 0.5, 0.8, -0.8) + rng.normal(0.0, noise, size=n)
    y2 = 0.2 * X[:, 1] + rng.normal(0.0, noise, size=n)
    Y = np.column_stack([y0, y1, y2])
    return X, Y


def test_hibso_ie_step_vs_smooth_and_group_attribution():
    mesh = _unit_square_mesh(220, aligned=True)
    cfg = HiBSOL1Config(degree=1, lam_grad=1e-3, alpha0=0.05, alpha1=0.0, delta0=1e-2, max_iter=15)
    X_tr, Y_tr = _sample_step_field(n=450, noise=0.06, seed=1)
    X_va, Y_va = _sample_step_field(n=350, noise=0.06, seed=2)

    fit = HiBSOL1Model(mesh, cfg).fit(X_tr, Y_tr)
    expl = explain_model(
        fit,
        X_tr,
        Y_tr,
        X_val=X_va,
        Y_val=Y_va,
        n_boot=8,
        n_top_cf=12,
        n_ctrl_cf=12,
        channel_names=["g_step_hi", "g_step_lo", "g_smooth"],
        groups={"step_mod": ["g_step_hi", "g_step_lo"], "bg_mod": ["g_smooth"]},
        seed=3,
        dataset="synthetic",
        sample="step_x05",
    )
    dfs = expl.to_dataframes()
    assert set(dfs.keys()) == {
        "edge_evidence",
        "counterfactual_effects",
        "interface_stability",
        "interface_uncertainty",
        "group_attribution",
    }

    # Top jump edges must show significantly higher counterfactual Delta_e than low-jump controls
    cf = dfs["counterfactual_effects"]
    top_delta = cf.loc[cf["role"] == "top_jump", "delta_e"].mean()
    ctrl_delta = cf.loc[cf["role"] == "control_low_jump", "delta_e"].mean()
    assert np.isfinite(top_delta) and top_delta > 0.015
    assert top_delta > ctrl_delta + 0.015

    # Active edges must be more stable than inactive background edges
    stab = dfs["interface_stability"]
    assert stab.loc[stab["ref_active"], "S_e"].mean() > stab.loc[~stab["ref_active"], "S_e"].mean() + 0.3

    # Exact additive group attribution sums to 1.0 and step_mod dominates bg_mod
    ga = dfs["group_attribution"]
    sums = ga.groupby("edge_idx")["group_energy_frac"].sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-6)
    step_frac = ga.loc[ga["group"] == "step_mod", "group_energy_frac"].mean()
    assert step_frac > 0.85

    # Separated uncertainty columns exist and remain distinct
    unc = dfs["interface_uncertainty"]
    for col in ["expr_pred_sd", "jump_mag_sd", "location_shift_sd", "selection_ci_width", "mesh_h_e"]:
        assert col in unc.columns

    # Smooth linear field should have negligible counterfactual necessity
    rng = np.random.default_rng(7)
    X_s_tr = rng.uniform(0.02, 0.98, size=(350, 2))
    Y_s_tr = (0.5 * X_s_tr[:, 0] - 0.3 * X_s_tr[:, 1] + rng.normal(0.0, 0.05, size=350))[:, None]
    X_s_va = rng.uniform(0.02, 0.98, size=(250, 2))
    Y_s_va = (0.5 * X_s_va[:, 0] - 0.3 * X_s_va[:, 1] + rng.normal(0.0, 0.05, size=250))[:, None]
    fit_s = HiBSOL1Model(mesh, cfg).fit(X_s_tr, Y_s_tr)
    cf_s = compute_counterfactual_necessity(fit_s, X_s_va, Y_s_va, n_top=10, n_control=10, seed=7)
    assert abs(cf_s.loc[cf_s["role"] == "top_jump", "delta_e"].mean()) < 0.02


def test_hibso_ie_faithfulness_and_randomization():
    mesh = _unit_square_mesh(200, aligned=True)
    cfg = HiBSOL1Config(degree=1, lam_grad=1e-3, alpha0=0.05, alpha1=0.0, delta0=1e-2, max_iter=15)
    X_tr, Y_tr = _sample_step_field(n=450, noise=0.06, seed=11)
    X_va, Y_va = _sample_step_field(n=350, noise=0.06, seed=12)
    fit = HiBSOL1Model(mesh, cfg).fit(X_tr, Y_tr)

    di = evaluate_deletion_insertion(fit, X_va, Y_va, fractions=(0.05, 0.10, 0.25))
    assert (di["comprehensiveness"] > 0.02).all()
    assert (di["comprehensiveness_vs_rand"] > 0.02).all()
    assert di.loc[di["frac"] == 0.10, "sufficiency_recovery"].iloc[0] > 0.80

    rnd = evaluate_randomization_checks(HiBSOL1Model, mesh, cfg, X_tr, Y_tr, X_va, Y_va, fit, seed=13)
    assert abs(rnd["spearman_model_rand"]) < 0.20
    assert abs(rnd["spearman_label_perm"]) < 0.30
    assert rnd["comp_true_8pct"] > rnd["comp_label_perm_8pct"] + 0.02
    assert rnd["comp_true_8pct"] > rnd["comp_rand_scores_8pct"] + 0.02

    # Dense unaligned mesh also shows positive comprehensiveness
    mesh_u = _unit_square_mesh(220, aligned=False)
    X_tr_u, Y_tr_u = _sample_step_field(n=900, noise=0.06, seed=17)
    fit_u = HiBSOL1Model(mesh_u, cfg).fit(X_tr_u, Y_tr_u)
    di_u = evaluate_deletion_insertion(fit_u, X_va, Y_va, fractions=(0.05, 0.10))
    assert (di_u["comprehensiveness"] > 0.0).all()
    assert (di_u["sufficiency_recovery"] > 0.80).all()


def test_lscp_repairs_heteroscedastic_local_coverage():
    rng = np.random.default_rng(42)

    def draw(n):
        X = rng.uniform(0.0, 1.0, size=(n, 2))
        # Strong spatial heteroscedasticity: low noise on left, 8x higher noise on right
        sd_true = np.where(X[:, 0] < 0.5, 0.2, 1.6)
        mu_true = np.sin(2.0 * np.pi * X[:, 0])
        y = mu_true + rng.normal(0.0, sd_true)
        return X, y, mu_true, np.ones_like(y)  # homoscedastic model sd underestimates right side

    X_cal, y_cal, mu_cal, sd_cal = draw(800)
    X_te, y_te, mu_te, sd_te = draw(1000)

    glob = conformalize_intervals(y_cal, mu_cal, sd_cal, mu_te, sd_te, alpha=0.10)
    loc = lscp_intervals(X_cal, y_cal, mu_cal, sd_cal, X_te, mu_te, sd_te, alpha=0.10, k_neighbors=80)

    m_glob = evaluate_spatial_coverage(X_te, y_te, glob["lo"], glob["hi"], mu_te, sd_te, alpha=0.10)
    m_loc = evaluate_spatial_coverage(X_te, y_te, loc["lo"], loc["hi"], mu_te, sd_te, alpha=0.10)

    # Global split-conformal severely undercovers the noisy right half
    assert m_glob["worst_decile_cov"] < 0.78
    # LSCP repairs worst-decile localized coverage substantially and stays near nominal 90% overall
    assert m_loc["worst_decile_cov"] > m_glob["worst_decile_cov"] + 0.12
    assert 0.85 <= m_loc["coverage"] <= 0.95
    assert m_loc["winkler"] < m_glob["winkler"]
