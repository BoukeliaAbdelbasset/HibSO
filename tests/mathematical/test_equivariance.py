import numpy as np

from hibso.biomarkers.gradient_contrast import normal_gradient_contrast
from hibso.geometry.triangulation import Mesh
from hibso.models.dasso import DassoConfig, DassoModel, Operators
from hibso.models.edge_network import edge_features
from hibso.models.observation_models import GaussianObs
from hibso.splines.derivatives import evaluate_gradient
from hibso.splines.evaluation import point_matrix


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def test_rigid_motion_equivariance(mesh):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 2, (1500, 2)); X = X[mesh.locate(X) >= 0]
    y = (np.where(X[:, 0] > 0.8, 1.0, 0.0) + 0.3 * np.sin(2 * X[:, 1]) + 0.03 * rng.normal(size=len(X)))[:, None]
    R, t = rot(0.9), np.array([3.0, -1.5])
    mesh2 = Mesh(mesh.verts @ R.T + t, mesh.tris.copy(), None)
    X2 = X @ R.T + t
    cfg = DassoConfig(lam_bend=1e-5, max_outer=40)
    B1, _ = point_matrix(mesh, X, 2); B2, _ = point_matrix(mesh2, X2, 2)
    m1, m2 = DassoModel(mesh, cfg), DassoModel(mesh2, cfg)
    f1 = m1.fit(GaussianObs(B1, y)); f2 = m2.fit(GaussianObs(B2, y))
    # scalar field: f2(R x + t) = f1(x)
    Q = rng.uniform(0, 2, (200, 2)); Q = Q[mesh.locate(Q) >= 0]
    p1, _ = f1.predict(Q); p2, _ = f2.predict(Q @ R.T + t)
    assert np.allclose(p1, p2, atol=1e-7)
    # gradient transforms as a vector: grad f2 = R grad f1
    # use one-sided gradient in an explicit triangle to avoid edge ambiguity
    tri = mesh.locate(Q)
    g1 = evaluate_gradient(mesh, f1.C, Q, 2, tri_idx=tri)[:, :, 0]
    g2 = evaluate_gradient(mesh2, f2.C, Q @ R.T + t, 2, tri_idx=tri)[:, :, 0]
    assert np.allclose(g2, g1 @ R.T, atol=1e-6)
    assert not np.allclose(g2, g1, atol=1e-3)  # gradients are NOT rotation invariant
    # gates (scalars) and normal-gradient contrast are invariant
    assert np.allclose(f1.g0, f2.g0, atol=1e-7)
    G1 = normal_gradient_contrast(mesh, f1.C, 2); G2 = normal_gradient_contrast(mesh2, f2.C, 2)
    assert np.allclose(G1, G2, atol=1e-6)
    # edge descriptors invariant
    F1 = edge_features(mesh, m1.ops, X, y); F2 = edge_features(mesh2, m2.ops, X2, y)
    assert np.allclose(F1, F2, atol=1e-8)
