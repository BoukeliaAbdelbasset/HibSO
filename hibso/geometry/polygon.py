"""Polygonal tissue domains: construction from masks / point clouds / GeoJSON, with holes."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon, shape
from shapely.ops import unary_union
from shapely import affinity


@dataclass
class Domain:
    """A (possibly multi-component) planar domain with holes.

    ``polygons`` is a list of shapely Polygons with interiors representing cavities.
    """

    polygons: list[Polygon]
    meta: dict = field(default_factory=dict)

    @property
    def geometry(self):
        return MultiPolygon(self.polygons) if len(self.polygons) != 1 else self.polygons[0]

    @property
    def area(self) -> float:
        return float(sum(p.area for p in self.polygons))

    @property
    def n_holes(self) -> int:
        return int(sum(len(p.interiors) for p in self.polygons))

    def contains(self, xy: np.ndarray) -> np.ndarray:
        import shapely

        pts = shapely.points(np.asarray(xy, dtype=float))
        return shapely.contains(self.geometry, pts) | shapely.touches(self.geometry, pts)

    def validate(self) -> dict:
        """Validity report (simple, no self-intersection, positive area, holes inside shells)."""
        rep = {"valid": True, "problems": []}
        for k, p in enumerate(self.polygons):
            if not p.is_valid:
                rep["valid"] = False
                rep["problems"].append(f"polygon {k} invalid")
            if p.area <= 0:
                rep["valid"] = False
                rep["problems"].append(f"polygon {k} has non-positive area")
        rep["n_polygons"] = len(self.polygons)
        rep["n_holes"] = self.n_holes
        rep["area"] = self.area
        return rep


def _clean(poly: Polygon, simplify_tol: float, min_hole_area: float, min_poly_area: float):
    if simplify_tol > 0:
        poly = poly.simplify(simplify_tol, preserve_topology=True)
    holes = [h for h in poly.interiors if Polygon(h).area >= min_hole_area]
    poly = Polygon(poly.exterior, holes)
    if not poly.is_valid:
        poly = poly.buffer(0)
    out = []
    geoms = [poly] if isinstance(poly, Polygon) else list(getattr(poly, "geoms", []))
    for g in geoms:
        if isinstance(g, Polygon) and g.area >= min_poly_area:
            out.append(g)
    return out


def domain_from_polygons(polys: Iterable[Polygon], simplify_tol=0.0, min_hole_area=0.0, min_poly_area=0.0) -> Domain:
    out = []
    for p in polys:
        out.extend(_clean(p, simplify_tol, min_hole_area, min_poly_area))
    if not out:
        raise ValueError("empty domain after cleaning")
    return Domain(out)


def domain_from_mask(mask: np.ndarray, pixel_size: float = 1.0, origin=(0.0, 0.0), simplify_tol: float = 1.0,
                     min_hole_area: float = 25.0, min_poly_area: float = 100.0) -> Domain:
    """Extract polygon(s) with holes from a binary tissue mask (row=y, col=x).

    Contours are traced at the 0.5 iso-level (pixel centres at integer coordinates); the
    even-odd rule (symmetric difference of nested contours) yields holes. Areas/tolerances
    are in *pixel* units; coordinates are then scaled by ``pixel_size`` and shifted by ``origin``.
    """
    from skimage.measure import find_contours

    m = np.pad(np.asarray(mask).astype(float), 1)
    contours = find_contours(m, 0.5)
    polys = []
    for c in contours:
        if len(c) < 4:
            continue
        xy = np.stack([c[:, 1] - 1, c[:, 0] - 1], axis=1)  # (x, y), undo padding
        p = Polygon(xy)
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty or p.area < 1:
            continue
        polys.append(p)
    if not polys:
        raise ValueError("no contours in mask")
    # even-odd fill
    acc = None
    for p in sorted(polys, key=lambda q: -q.area):
        acc = p if acc is None else acc.symmetric_difference(p)
    geoms = [acc] if isinstance(acc, Polygon) else [g for g in acc.geoms if isinstance(g, Polygon)]
    dom = domain_from_polygons(geoms, simplify_tol, min_hole_area, min_poly_area)
    dom = Domain([affinity.translate(affinity.scale(p, pixel_size, pixel_size, origin=(0, 0)), origin[0], origin[1])
                  for p in dom.polygons], meta={"source": "mask"})
    return dom


def domain_from_geojson(path_or_obj, scale: float = 1.0, offset=(0.0, 0.0), simplify_tol=0.0,
                        min_hole_area=0.0, min_poly_area=0.0) -> Domain:
    """Load polygons (possibly with holes) from a GeoJSON file/dict (Polygon/MultiPolygon features)."""
    if isinstance(path_or_obj, (str, bytes)) or hasattr(path_or_obj, "__fspath__"):
        with open(path_or_obj) as f:
            obj = json.load(f)
    else:
        obj = path_or_obj
    feats = obj["features"] if obj.get("type") == "FeatureCollection" else [obj]
    polys: list[Polygon] = []
    for f in feats:
        g = shape(f["geometry"] if "geometry" in f else f)
        if isinstance(g, Polygon):
            polys.append(g)
        elif isinstance(g, MultiPolygon):
            polys.extend(g.geoms)
    polys = [affinity.translate(affinity.scale(p, scale, scale, origin=(0, 0)), *offset) for p in polys]
    return domain_from_polygons(polys, simplify_tol, min_hole_area, min_poly_area)


def alpha_shape_domain(points: np.ndarray, alpha: float, min_hole_area: float = 0.0, min_poly_area: float = 0.0) -> Domain:
    """Alpha-shape fallback: union of Delaunay triangles with circumradius < 1/alpha.

    ``alpha`` has units 1/length. Results are sensitive to alpha; use
    :func:`alpha_sensitivity` and never treat low-density regions as anatomical cavities
    without independent evidence.
    """
    from scipy.spatial import Delaunay

    pts = np.asarray(points, float)
    tri = Delaunay(pts)
    keep = []
    for s in tri.simplices:
        a, b, c = pts[s]
        la, lb, lc = np.linalg.norm(b - c), np.linalg.norm(a - c), np.linalg.norm(a - b)
        area = 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area < 1e-14:
            continue
        r = la * lb * lc / (4 * area)
        if r < 1.0 / alpha:
            keep.append(Polygon([a, b, c]))
    if not keep:
        raise ValueError("alpha too large: empty alpha shape")
    u = unary_union(keep)
    geoms = [u] if isinstance(u, Polygon) else list(u.geoms)
    return domain_from_polygons(geoms, 0.0, min_hole_area, min_poly_area)


def alpha_sensitivity(points: np.ndarray, alphas: Sequence[float]) -> list[dict]:
    """Report area / #components / #holes as a function of alpha (parameter sensitivity)."""
    rows = []
    for a in alphas:
        try:
            d = alpha_shape_domain(points, a)
            rows.append({"alpha": a, "area": d.area, "n_polygons": len(d.polygons), "n_holes": d.n_holes})
        except ValueError:
            rows.append({"alpha": a, "area": 0.0, "n_polygons": 0, "n_holes": 0})
    return rows


def isolated_points(points: np.ndarray, radius: float, min_neighbors: int = 1) -> np.ndarray:
    """Boolean mask of points with fewer than ``min_neighbors`` neighbours within ``radius``."""
    from scipy.spatial import cKDTree

    t = cKDTree(points)
    cnt = np.array([len(x) - 1 for x in t.query_ball_point(points, radius)])
    return cnt < min_neighbors


@dataclass
class Similarity:
    """Similarity transform x_norm = s * R (x - c), used for mesh <-> image coordinates."""

    scale: float = 1.0
    center: tuple = (0.0, 0.0)
    rotation: float = 0.0  # radians

    def forward(self, xy: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.rotation), np.sin(self.rotation)
        R = np.array([[c, -s], [s, c]])
        return self.scale * (np.asarray(xy, float) - np.asarray(self.center)) @ R.T

    def inverse(self, xy: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.rotation), np.sin(self.rotation)
        R = np.array([[c, -s], [s, c]])
        return (np.asarray(xy, float) / self.scale) @ R + np.asarray(self.center)


def normalizing_transform(domain: Domain, target_scale: float = 1.0) -> Similarity:
    """Translate to the domain centroid and scale so that sqrt(area) == target_scale."""
    cen = domain.geometry.centroid
    return Similarity(scale=target_scale / np.sqrt(domain.area), center=(cen.x, cen.y))


def apply_to_domain(domain: Domain, tf: Similarity) -> Domain:
    def tr(p: Polygon) -> Polygon:
        ext = tf.forward(np.asarray(p.exterior.coords))
        holes = [tf.forward(np.asarray(h.coords)) for h in p.interiors]
        return Polygon(ext, holes)

    return Domain([tr(p) for p in domain.polygons], meta=dict(domain.meta))
