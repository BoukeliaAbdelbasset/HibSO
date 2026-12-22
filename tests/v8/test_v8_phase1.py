"""V8 Phase 1 unit tests: Cached-ADMM equivalence, Rao LM identity, and Split-Conformal Abstention."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from shapely.geometry import Polygon

from hibso.explainability import compute_rao_lm_test
from hibso.gcie import ConformalAbstainer, compute_v8_gof_axes, run_refit_parametric_bootstrap
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.models import HiBSOL1Config, HiBSOL1Model, fit_hibso_admm_batch
from hibso.null_models.anisotropic_gp import fit_aniso_gp_null, generate_aniso_gp_surrogate


def _sample_3c(seed: int = 0, n: int = 240):
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    h = [
        [(0.20, 0.20), (0.33, 0.20), (0.33, 0.34), (0.20, 0.34)],
        [(0.62, 0.18), (0.76, 0.18), (0.76, 0.31), (0.62, 0.31)],
        [(0.38, 0.62), (0.54, 0.62), (0.54, 0.76), (0.38, 0.76)],
    ]
    mesh = triangulate_domain(Domain([Polygon(ext, h)]), max_area=1.0 / 110.0, min_angle=25.0)
    rng = np.random.default_rng(seed)
    pts = []
    while sum(len(x) for x in pts) < n:
        c = rng.uniform(0.02, 0.98, size=(600, 2))
        pts.append(c[mesh.domain.contains(c)])
    X = np.vstack(pts)[:n]
    return mesh, X


def test_cached_admm_matches_irls_jumps() -> None:
    mesh, X = _sample_3c(seed=1, n=240)
    rng = np.random.default_rng(2)
    step = (X[:, 0] > 0.5).astype(float)
    Y = np.column_stack([
        0.5 * step + 0.2 * np.sin(2 * np.pi * X[:, 1]) + rng.normal(0, 0.08, len(X)),
        -0.4 * step + 0.2 * np.cos(2 * np.pi * X[:, 0]) + rng.normal(0, 0.08, len(X)),
    ])
    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, lam_bend=0.0, alpha0=0.06, alpha1=0.0, noise_scale=True, max_iter=20)
    ns = fit_aniso_gp_null(X, Y, seed=0)
    Ys = np.array([generate_aniso_gp_surrogate(ns, X, seed=100 + b) for b in range(6)])

    fit_obs, J0_admm, _, C_surr, timing = fit_hibso_admm_batch(
        mesh, X, Y, Ys, cfg, admm_iters=60, admm_tol=1e-5, return_surr_C=True,
    )
    assert C_surr is not None and C_surr.shape[0] == 6
    assert timing.backend in {"cholmod-cached-admm", "superlu-symmetric-mmd-ata-fallback-cached-admm"}

    # Compare every surrogate jump vector against direct IRLS with frozen noise_scale=False
    cfg_s = HiBSOL1Config(**cfg.to_dict())
    cfg_s.noise_scale = False
    mod_s = HiBSOL1Model(mesh, cfg_s, ops=fit_obs.ops)
    for b in range(6):
        fb = mod_s.fit(X, Ys[b], alpha0_edge=fit_obs.alpha0_eff, alpha1_edge=fit_obs.alpha1_eff)
        r_sp = float(spearmanr(J0_admm[b], fb.J0).statistic)
        r_pe = float(np.corrcoef(J0_admm[b], fb.J0)[0, 1])
        assert r_sp >= 0.99, f"ADMM vs IRLS Spearman={r_sp:.4f} < 0.99"
        assert r_pe >= 0.99, f"ADMM vs IRLS Pearson={r_pe:.4f} < 0.99"


def test_rao_lm_exact_quadratic_identity_and_step_signal() -> None:
    mesh, X = _sample_3c(seed=3, n=260)
    rng = np.random.default_rng(4)
    step = (X[:, 0] > 0.5).astype(float)
    Y = (step + rng.normal(0, 0.08, len(X)))[:, None]
    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, lam_bend=0.0, alpha0=0.06, alpha1=0.0, noise_scale=True, max_iter=15)
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y)
    mids = mesh.midpoints[mesh.interior]
    step_edges = np.where(np.abs(mids[:, 0] - 0.5) < 0.08)[0]
    ctrl_edges = np.where(mids[:, 0] < 0.22)[0][:len(step_edges)]

    res_s = compute_rao_lm_test(fit, step_edges)
    res_c = compute_rao_lm_test(fit, ctrl_edges)
    assert res_s.quad_obj_diff_check < 1e-8, f"Identity mismatch: {res_s.quad_obj_diff_check}"
    assert res_c.quad_obj_diff_check < 1e-8
    assert res_s.t_lm_obs > 5.0 * max(res_c.t_lm_obs, 1e-6)


def test_conformal_abstainer_quantile_and_monotonicity() -> None:
    rng = np.random.default_rng(9)
    cal = [
        {"t_dir_pos": float(abs(rng.normal(0.05, 0.03))), "t_rot": float(abs(rng.normal(0.1, 0.05))), "t_tail": float(abs(rng.normal(0.2, 0.1)))}
        for _ in range(120)
    ]
    ab05 = ConformalAbstainer.fit(cal, alpha_fa=0.05)
    ab10 = ConformalAbstainer.fit(cal, alpha_fa=0.10)
    assert ab05.tau_fa >= ab10.tau_fa
    extreme = {"t_dir_pos": 2.0, "t_rot": 1.5, "t_tail": 10.0}
    assert ab05.predict_abstain(extreme) is True
    assert ab05.predict_abstain({"t_dir_pos": 0.04, "t_rot": 0.08, "t_tail": 0.15}) is False


def test_v7_noise_scale_single_application_regression(monkeypatch) -> None:
    """Explicit V8 guard preserving V7 noise_scale double-scaling fix."""
    mesh, X = _sample_3c(seed=15, n=180)
    rng = np.random.default_rng(16)
    Y = (0.3 * np.sin(2.0 * np.pi * X[:, 0]) + rng.normal(0.0, 0.08, len(X)))[:, None]
    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, lam_bend=0.0, alpha0=0.06, alpha1=0.0, noise_scale=True, max_iter=10)
    fit_obs = HiBSOL1Model(mesh, cfg).fit(X, Y)
    seen = []
    orig_fit = HiBSOL1Model.fit

    def _spy(self, *args, **kwargs):
        out = orig_fit(self, *args, **kwargs)
        if kwargs.get("alpha0_edge") is not None:
            seen.append(out.alpha0_eff.copy())
        return out

    monkeypatch.setattr(HiBSOL1Model, "fit", _spy)
    run_refit_parametric_bootstrap(mesh, X, Y, cfg, B=5, seed=7, refit_null=False, plotting_pos="hazen")
    assert len(seen) == 5
    for a0 in seen:
        assert np.allclose(a0, fit_obs.alpha0_eff, rtol=0.0, atol=1e-12)
