"""Mesh refinement strategies."""
from __future__ import annotations

import numpy as np

from .polygon import Domain
from .triangulation import Mesh, triangulate_domain, uniform_refine


def refine_levels(mesh: Mesh, n: int) -> Mesh:
    for _ in range(n):
        mesh = uniform_refine(mesh)
    return mesh


def mesh_with_target_triangles(domain: Domain, n_target: int, min_angle: float = 25.0, tol: float = 0.1,
                               max_iter: int = 12, extra_points=None) -> Mesh:
    """Bisection on the maximum-area constraint to hit roughly ``n_target`` triangles."""
    lo, hi = domain.area / (4.0 * n_target), domain.area / (0.25 * n_target)
    best = None
    for _ in range(max_iter):
        a = np.sqrt(lo * hi)
        m = triangulate_domain(domain, max_area=a, min_angle=min_angle, extra_points=extra_points)
        best = m
        r = m.n_tris / n_target
        if abs(r - 1) < tol:
            break
        if r > 1:
            lo = a
        else:
            hi = a
    return best


def refine_by_indicator(mesh: Mesh, indicator: np.ndarray, frac: float = 0.2, min_angle: float = 25.0) -> Mesh:
    """Adaptive refinement: halve the max-area constraint for the top ``frac`` indicator triangles.

    Implemented with Triangle's per-triangle area constraints via a two-pass call.
    """
    import triangle as tr

    k = max(int(frac * mesh.n_tris), 1)
    sel = np.argsort(indicator)[-k:]
    req = np.full(mesh.n_tris, -1.0)
    req[sel] = 0.5 * mesh.areas[sel]
    # Rebuild PSLG from mesh (vertices+boundary edges) and carry per-triangle constraints
    segs = mesh.edges[mesh.boundary]
    holes = []
    if mesh.domain is not None:
        from shapely.geometry import Polygon

        for poly in mesh.domain.polygons:
            for h in poly.interiors:
                holes.append(Polygon(h).representative_point().coords[0])
    inp = {"vertices": mesh.verts, "segments": segs.astype(np.int32), "triangles": mesh.tris.astype(np.int32),
           "triangle_max_area": req}
    if holes:
        inp["holes"] = np.asarray(holes)
    t = tr.triangulate(inp, f"praq{min_angle:g}")
    return Mesh(t["vertices"], t["triangles"], mesh.domain)
