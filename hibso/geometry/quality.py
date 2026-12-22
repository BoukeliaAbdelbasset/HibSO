"""Mesh quality assessment and consistency checks."""
from __future__ import annotations

import numpy as np

from .triangulation import Mesh


def triangle_angles(mesh: Mesh) -> np.ndarray:
    """Interior angles in degrees, shape (M, 3)."""
    v = mesh.verts[mesh.tris]
    out = np.zeros((len(v), 3))
    for i in range(3):
        a = v[:, (i + 1) % 3] - v[:, i]
        b = v[:, (i + 2) % 3] - v[:, i]
        cos = np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        out[:, i] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return out


def quality_report(mesh: Mesh, min_angle_thresh: float = 10.0, min_area_ratio: float = 1e-6) -> dict:
    ang = triangle_angles(mesh)
    area = mesh.areas
    degenerate = (ang.min(1) < min_angle_thresh) | (area < min_area_ratio * np.median(area))
    used = np.zeros(mesh.n_verts, bool)
    used[mesh.tris.ravel()] = True
    rep = {
        "n_vertices": int(mesh.n_verts),
        "n_triangles": int(mesh.n_tris),
        "n_interior_edges": int(len(mesh.interior)),
        "n_boundary_edges": int(len(mesh.boundary)),
        "min_angle_deg": float(ang.min()),
        "median_min_angle_deg": float(np.median(ang.min(1))),
        "max_angle_deg": float(ang.max()),
        "n_degenerate": int(degenerate.sum()),
        "all_ccw": bool((area > 0).all()),
        "total_area": float(area.sum()),
        "n_isolated_vertices": int((~used).sum()),
        "area_ratio_max_min": float(area.max() / area.min()),
    }
    if mesh.domain is not None:
        rep["domain_area"] = float(mesh.domain.area)
        rep["area_rel_error"] = float(abs(area.sum() - mesh.domain.area) / mesh.domain.area)
    return rep


def boundary_preserved(mesh: Mesh, tol: float = 1e-9) -> bool:
    """Every domain boundary vertex is a mesh vertex and every mesh boundary edge lies on the domain boundary."""
    if mesh.domain is None:
        return True
    import shapely
    from shapely.geometry import MultiLineString

    geom = mesh.domain.geometry
    bd = geom.boundary
    p = shapely.points(mesh.verts[mesh.edges[mesh.boundary, 0]])
    q = shapely.points(mesh.verts[mesh.edges[mesh.boundary, 1]])
    ok = (shapely.distance(bd, p) < tol).all() and (shapely.distance(bd, q) < tol).all()
    # every original polygon vertex present
    V = mesh.verts
    from scipy.spatial import cKDTree

    tree = cKDTree(V)
    orig = []
    for poly in mesh.domain.polygons:
        orig.append(np.asarray(poly.exterior.coords)[:-1])
        for h in poly.interiors:
            orig.append(np.asarray(h.coords)[:-1])
    orig = np.vstack(orig)
    d, _ = tree.query(orig)
    return bool(ok and (d < tol).all())


def holes_preserved(mesh: Mesh) -> bool:
    """No triangle centroid lies inside a hole / outside the domain."""
    if mesh.domain is None:
        return True
    cen = mesh.verts[mesh.tris].mean(1)
    return bool(mesh.domain.contains(cen).all())
