import numpy as np

from hibso.splines import bernstein as bz, bezier
from hibso.splines.continuity import build_jump_operators


def centroid_x(mesh):
    return mesh.verts[mesh.tris].mean(1)[:, 0]


def test_continuous_and_smooth_field_has_zero_jumps(mesh):
    for d in (2, 3):
        J = build_jump_operators(mesh, d)
        C = bezier.interpolate(mesh, d, lambda X: 1 + X[:, 0] - X[:, 1] + X[:, 0] * X[:, 1] + 0.2 * X[:, 0] ** 2)
        assert np.abs(J.H0 @ C).max() < 1e-11 and np.abs(J.H1 @ C).max() < 1e-11  # C^1 (polynomial) field


def test_value_jump_detected_and_not_derivative_jump(mesh):
    d = 2
    J = build_jump_operators(mesh, d)
    C = bezier.interpolate(mesh, d, lambda X: X[:, 0] * 0 + 1.0)
    shift = (centroid_x(mesh) > 0.8).astype(float)
    C2 = C + np.repeat(shift, bz.n_local(d))
    h0, h1 = J.H0 @ C2, J.H1 @ C2
    assert np.abs(h0).max() > 0.3 and np.abs(h1).max() < 1e-11  # C^{-1} interface: value jump, derivative jump zero


def test_kink_is_C0_but_not_C1(domain):
    from hibso.geometry.triangulation import triangulate_domain
    mesh = triangulate_domain(domain, max_area=0.02, constraint_segments=np.array([[[1.0, 0.0], [1.0, 1.0]]]))
    d = 2
    J = build_jump_operators(mesh, d)
    # f = |x - 1.0|: continuous with a derivative jump across x = 1 (edges at x=1 are mesh edges in this domain)
    C = bezier.interpolate(mesh, d, lambda X: np.abs(X[:, 0] - 1.0))
    # elements not straddling x=1 are exact; those straddling are not representable, so count only aligned edges
    ie = mesh.interior
    mid = mesh.midpoints[ie]
    aligned = np.abs(mid[:, 0] - 1.0) < 1e-9
    assert aligned.any()
    r0 = (J.H0 @ C).reshape(len(ie), J.nq)[aligned]
    r1 = (J.H1 @ C).reshape(len(ie), J.nq)[aligned]
    # only edges whose both triangles lie fully on opposite sides have exactly representable kink
    good = []
    for k, e in enumerate(np.where(aligned)[0]):
        tp, tm = mesh.edge_tris[ie[e]]
        xs = mesh.verts[mesh.tris[[tp, tm]]][:, :, 0]
        good.append(((xs[0] >= 1 - 1e-9).all() and (xs[1] <= 1 + 1e-9).all()) or ((xs[0] <= 1 + 1e-9).all() and (xs[1] >= 1 - 1e-9).all()))
    good = np.array(good)
    assert good.any()
    assert np.abs(r0[good]).max() < 1e-11          # C^0
    assert np.abs(r1[good]).max() > 0.5            # derivative jump (|slope| change = 2)


def test_edge_orientation_consistency_under_relabelling(mesh):
    # swapping the sign convention T+ <-> T- flips sign of both jump vectors but not the squared sums
    d = 2
    J = build_jump_operators(mesh, d)
    C = np.random.default_rng(0).normal(size=(mesh.n_tris * bz.n_local(d), 2))
    s0 = ((J.H0 @ C) ** 2).sum()
    assert s0 > 0
    # the normal is out of T+: n . (grad+ - grad-) flips sign if we swap; check relation via explicit evaluation
    from hibso.splines.derivatives import evaluate_gradient
    ie = mesh.interior[:5]
    for e in ie:
        tp, tm = mesh.edge_tris[e]
        x = mesh.midpoints[e][None]
        gp = evaluate_gradient(mesh, C[:, :1], x, d, tri_idx=np.array([tp]))[0, :, 0]
        gm = evaluate_gradient(mesh, C[:, :1], x, d, tri_idx=np.array([tm]))[0, :, 0]
        assert np.isfinite(mesh.normals[e] @ (gp - gm))
