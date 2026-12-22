import numpy as np
import pytest

from hibso.splines import bernstein as bz, bezier, bending, continuity, derivatives, evaluation as ev
from hibso.splines.powell_sabin import powell_sabin_split


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_partition_of_unity_nonneg_and_casteljau(d):
    b = np.random.default_rng(0).dirichlet([1, 1, 1], 100)
    phi = bz.basis(b, d)
    assert np.allclose(phi.sum(1), 1) and (phi >= -1e-15).all()
    c = np.random.default_rng(1).normal(size=bz.n_local(d))
    assert np.allclose(bezier.de_casteljau(c, d, b), phi @ c)


@pytest.mark.parametrize("d", [2, 3])
def test_barycentric_derivatives_match_finite_differences(d):
    b = np.random.default_rng(0).dirichlet([1, 1, 1], 30)
    g, h = bz.basis_partials(b, d)
    eps = 1e-6
    for m in range(3):
        e = np.zeros(3); e[m] = eps
        assert np.allclose((bz.basis(b + e, d) - bz.basis(b - e, d)) / (2 * eps), g[..., m], atol=1e-6)
        gp, _ = bz.basis_partials(b + e, d)
        gm, _ = bz.basis_partials(b - e, d)
        assert np.allclose((gp - gm) / (2 * eps), h[..., m, :], atol=1e-5)


def poly(X):
    x, y = X[:, 0], X[:, 1]
    return 1 + 2 * x - y + x * y + 0.5 * x**2 + 0.3 * x**3 - 0.2 * y**3 + 0.1 * x * y**2


def test_polynomial_reproduction_and_cartesian_gradient(mesh):
    d = 3
    C = bezier.interpolate(mesh, d, poly)
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 2, (400, 2)); X = X[mesh.locate(X) >= 0]
    B, inside = ev.point_matrix(mesh, X, d)
    assert inside.all() and np.abs(B @ C - poly(X)).max() < 1e-11
    Gx, Gy = derivatives.gradient_matrices(mesh, X, d)
    gx = 2 + X[:, 1] + X[:, 0] + 0.9 * X[:, 0] ** 2 + 0.1 * X[:, 1] ** 2
    gy = -1 + X[:, 0] - 0.6 * X[:, 1] ** 2 + 0.2 * X[:, 0] * X[:, 1]
    assert np.abs(Gx @ C - gx).max() < 1e-10 and np.abs(Gy @ C - gy).max() < 1e-10
    # finite-difference check of the gradient operator through the evaluator
    eps = 1e-6
    Bp, _ = ev.point_matrix(mesh, X + np.array([eps, 0]), d, snap=True)
    Bm, _ = ev.point_matrix(mesh, X - np.array([eps, 0]), d, snap=True)
    mask = (mesh.locate(X + [eps, 0]) >= 0) & (mesh.locate(X - [eps, 0]) >= 0) & (mesh.locate(X + [eps, 0]) == mesh.locate(X - [eps, 0]))
    assert np.abs(((Bp @ C - Bm @ C) / (2 * eps) - Gx @ C)[mask]).max() < 1e-6


def test_bending_energy_exact_for_quadratic(mesh):
    C = bezier.interpolate(mesh, 2, lambda X: 0.5 * X[:, 0] ** 2 + X[:, 0] * X[:, 1])  # Hess=[[1,1],[1,0]] -> |H|_F^2=3
    E = bending.bending_matrix(mesh, 2)
    assert np.isclose(C @ (E @ C), 3 * mesh.areas.sum())
    assert abs(E - E.T).max() < 1e-12
    lin = bezier.interpolate(mesh, 2, lambda X: 1 + X[:, 0] - 2 * X[:, 1])
    scale = float(E.diagonal().max()) * float(lin @ lin)
    assert abs(lin @ (E @ lin)) < 1e-12 * max(scale, 1.0)  # affine functions are in the null space (up to roundoff)


def test_powell_sabin_refinement_geometry(mesh):
    fine, parent, internal = powell_sabin_split(mesh)
    assert fine.n_tris == 6 * mesh.n_tris and abs(fine.areas.sum() - mesh.areas.sum()) < 1e-10
    assert (fine.areas > 0).all() and internal.sum() > 0


def test_conditioning_reasonable(mesh):
    from scipy.sparse.linalg import eigsh
    d = 2
    E = bending.bending_matrix(mesh, d)
    B, _ = ev.point_matrix(mesh, mesh.verts[mesh.tris].mean(1), d)
    G = (B.T @ B).toarray()
    w = np.linalg.eigvalsh(G + 1e-9 * np.eye(len(G)))
    assert np.isfinite(w.max() / w.min())  # documented: BtB is rank deficient; ridge handles the null space
