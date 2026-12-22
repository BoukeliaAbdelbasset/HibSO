"""Phase 2 unit tests: KKT outer-IRLS diagnostics, Schur solvers, and leakage-free SVG features."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from hibso.explainability.hard_constraint_solver import fit_constrained_hibso_l1
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model


def _cavity_mesh(max_area: float = 1.0 / 120.0):
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    hole = [(0.35, 0.35), (0.55, 0.35), (0.55, 0.55), (0.35, 0.55)]
    return triangulate_domain(Domain([Polygon(ext, [hole])]), max_area=max_area, min_angle=25.0)


def test_kkt_schur_solvers_accuracy_and_irls_monotonicity():
    mesh = _cavity_mesh(max_area=1.0 / 120.0)
    rng = np.random.default_rng(17)
    X = rng.uniform(0.02, 0.98, size=(300, 2))
    X = X[mesh.domain.contains(X)]
    Y = np.column_stack([
        (X[:, 0] >= 0.5).astype(float) + 0.05 * rng.normal(size=len(X)),
        0.5 * (X[:, 1] >= 0.5).astype(float) + 0.05 * rng.normal(size=len(X)),
    ])
    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, alpha0=0.06, noise_scale=True, max_iter=8)
    fit = HiBSOL1Model(mesh, cfg).fit(X, Y)
    eidx = np.argsort(fit.J0)[::-1][:8]
    # Include duplicates to verify SVD rank compression & singular-value gap logging
    eidx_dup = np.concatenate([eidx, eidx[:3]])

    sols = {}
    for sname in ("superlu_schur", "schur_iter_refine", "ldl_schur"):
        sol = fit_constrained_hibso_l1(fit, eidx_dup, mode="irls", max_iter=10, tol=1e-6, schur_solver=sname)
        assert sol.schur_solver == sname
        assert sol.constraint_rank < sol.raw_rows
        assert sol.primal_feasibility < 1e-10
        assert sol.kkt_stationarity < 1e-10
        assert sol.monotone_ok is True
        assert sol.n_outer_iters >= 1
        assert 0.0 < sol.min_kept_sv_ratio <= 1.0
        assert sol.wall_s >= 0.0
        sols[sname] = sol

    # All three solvers must agree on the constrained spline coefficients
    assert np.allclose(sols["superlu_schur"].C, sols["schur_iter_refine"].C, atol=1e-9, rtol=1e-9)
    assert np.allclose(sols["superlu_schur"].C, sols["ldl_schur"].C, atol=1e-9, rtol=1e-9)


def test_pathway_expansion_train_only_no_test_leakage():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from run_phase2_pathway_expansion import build_representations_train_only

    rng = np.random.default_rng(99)
    N, G = 160, 60
    X = rng.uniform(0.0, 1.0, size=(N, 2))
    E_a = rng.normal(size=(N, G))
    E_a[:, 0] += 3.0 * X[:, 0]
    E_b = E_a.copy()
    tr = np.arange(110)
    te = np.arange(110, N)
    # Corrupt TEST gene expression wildly; training-fitted SVG/PCA/NMF projections at train spots must be IDENTICAL!
    E_b[te, :] = 1e4 * rng.normal(size=(len(te), G))
    Y_pw = rng.normal(size=(N, 4))

    ra = build_representations_train_only(X[tr], E_a, Y_pw, tr)
    rb = build_representations_train_only(X[tr], E_b, Y_pw, tr)
    for k in ("pathways_4", "svg50_pca8", "svg50_pca16", "svg200_nmf8"):
        assert k in ra and k in rb
        assert np.allclose(ra[k][tr], rb[k][tr], atol=1e-10, rtol=1e-10)

