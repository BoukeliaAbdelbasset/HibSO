import numpy as np
from shapely.geometry import Polygon

from hibso.geometry.polygon import (Domain, Similarity, alpha_shape_domain, alpha_sensitivity, domain_from_mask,
                                    isolated_points, normalizing_transform)
from hibso.geometry.quality import boundary_preserved, holes_preserved, quality_report, triangle_angles
from hibso.geometry.triangulation import Mesh, triangulate_domain, uniform_refine


def test_polygon_valid_and_holes(domain):
    rep = domain.validate()
    assert rep["valid"] and rep["n_holes"] == 2


def test_mesh_preserves_boundary_and_holes(mesh):
    assert boundary_preserved(mesh)
    assert holes_preserved(mesh)


def test_mesh_area_consistency(mesh, domain):
    assert abs(mesh.areas.sum() - domain.area) < 1e-10 * domain.area


def test_triangle_orientation_and_no_degenerates(mesh):
    q = quality_report(mesh)
    assert q["all_ccw"] and q["n_degenerate"] == 0 and q["n_isolated_vertices"] == 0
    assert q["min_angle_deg"] > 20


def test_refinement_preserves_geometry(mesh, domain):
    m2 = uniform_refine(mesh)
    assert m2.n_tris == 4 * mesh.n_tris
    assert abs(m2.areas.sum() - domain.area) < 1e-10 and boundary_preserved(m2)


def test_edge_structure(mesh):
    # Euler characteristic for a domain with 2 holes: V - E + F = 1 - holes
    chi = mesh.n_verts - len(mesh.edges) + mesh.n_tris
    assert chi == 1 - 2
    assert len(mesh.interior) + len(mesh.boundary) == len(mesh.edges)
    # normals unit and out of T+
    n = mesh.normals[mesh.interior]
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    cen = mesh.verts[mesh.tris].mean(1)
    tp = mesh.edge_tris[mesh.interior, 0]
    assert np.all(np.einsum("ij,ij->i", n, mesh.midpoints[mesh.interior] - cen[tp]) > 0)


def test_mask_to_domain_hole_detection():
    mask = np.zeros((100, 120), bool)
    mask[10:90, 10:110] = True
    mask[40:60, 50:70] = False
    d = domain_from_mask(mask, 1.0)
    assert d.n_holes == 1 and abs(d.area - 7600) / 7600 < 0.02


def test_coordinate_transformation_roundtrip(domain):
    tf = normalizing_transform(domain)
    tf.rotation = 0.7
    x = np.random.default_rng(0).normal(size=(10, 2))
    assert np.allclose(tf.inverse(tf.forward(x)), x)


def test_alpha_shape_sensitivity_reports():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 1, (400, 2))
    rows = alpha_sensitivity(pts, [2, 5, 10, 20])
    assert len(rows) == 4 and rows[0]["area"] >= rows[-1]["area"]


def test_isolated_points():
    pts = np.vstack([np.random.default_rng(0).uniform(0, 1, (100, 2)), [[10, 10]]])
    assert isolated_points(pts, 0.5)[-1]
