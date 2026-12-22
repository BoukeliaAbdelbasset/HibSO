"""Synthetic irregular domains and fields with analytically known ground truth (Experiments 1-3).

Coordinates are normalised so that ``sqrt(area(Omega)) = 1``. Interfaces are zero level sets of
``phi_k``; a field is

    f(x) = s(x) + sum_k J_k H(phi_k(x)) + sum_k m_k max(phi_k(x), 0)

with smooth part ``s``, value jumps ``J_k`` (C^{-1} interfaces) and slope jumps ``m_k`` (C^0 kinks; derivative
jump ``m_k |grad phi_k|`` across the interface). Exact gradients away from interfaces are available.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon

from ..geometry.polygon import Domain
from ..geometry.triangulation import Mesh, triangulate_domain


# ---------------------------------------------------------------------------------------------------- domains
def make_domain(kind: str = "holes", seed: int = 0, n_holes: int = 3) -> Domain:
    """Non-convex domains with interior cavities, area normalised to 1."""
    rng = np.random.default_rng(seed)
    if kind == "square":
        shell = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        holes = []
    elif kind == "lshape":
        shell = Polygon([(0, 0), (1.0, 0), (1.0, 0.5), (0.5, 0.5), (0.5, 1.0), (0, 1.0)])
        holes = [Point(0.2, 0.25).buffer(0.08, 24)] if n_holes else []
    elif kind in ("holes", "blob"):
        th = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        r = 0.5 * (1 + 0.28 * np.sin(3 * th + rng.uniform(0, 6)) + 0.12 * np.sin(5 * th + rng.uniform(0, 6)))
        shell = Polygon(np.c_[0.5 + r * np.cos(th), 0.5 + r * np.sin(th)])
        holes, tries = [], 0
        while len(holes) < n_holes and tries < 500:
            tries += 1
            c = rng.uniform(0.2, 0.8, 2)
            rad = rng.uniform(0.04, 0.09)
            cand = Point(*c).buffer(rad, 24)
            if shell.buffer(-0.06).contains(cand) and all(cand.distance(h) > 0.08 for h in holes):
                holes.append(cand)
    else:
        raise ValueError(kind)
    poly = Polygon(shell.exterior, [h.exterior for h in holes])
    s = 1.0 / np.sqrt(poly.area)
    poly = affinity.scale(poly, s, s, origin=(0, 0))
    return Domain([poly], meta={"kind": kind, "seed": seed})


# ----------------------------------------------------------------------------------------------- level sets
@dataclass
class Interface:
    kind: str  # 'line' | 'circle' | 'sine'
    params: dict
    jump: float = 0.0  # value jump J
    slope: float = 0.0  # slope jump m (kink)

    def phi(self, X: np.ndarray) -> np.ndarray:
        p = self.params
        if self.kind == "line":  # n . (x - x0)
            n = np.array([np.cos(p["angle"]), np.sin(p["angle"])])
            return (X - np.asarray(p["x0"])) @ n
        if self.kind == "circle":
            return np.linalg.norm(X - np.asarray(p["c"]), axis=1) - p["r"]
        if self.kind == "sine":  # y - (y0 + A sin(k x + ph))
            return X[:, 1] - (p["y0"] + p["A"] * np.sin(p["k"] * X[:, 0] + p["ph"]))
        raise ValueError(self.kind)

    def grad_phi(self, X: np.ndarray) -> np.ndarray:
        p = self.params
        if self.kind == "line":
            n = np.array([np.cos(p["angle"]), np.sin(p["angle"])])
            return np.tile(n, (len(X), 1))
        if self.kind == "circle":
            d = X - np.asarray(p["c"])
            return d / np.linalg.norm(d, axis=1, keepdims=True)
        if self.kind == "sine":
            return np.stack([-p["A"] * p["k"] * np.cos(p["k"] * X[:, 0] + p["ph"]), np.ones(len(X))], 1)
        raise ValueError(self.kind)

    def curve_points(self, domain: Domain, n: int = 4000, extent=(-0.2, 1.2)) -> np.ndarray:
        """Densely sampled interface restricted to the domain."""
        p = self.params
        if self.kind == "line":
            nrm = np.array([np.cos(p["angle"]), np.sin(p["angle"])])
            tan = np.array([-nrm[1], nrm[0]])
            t = np.linspace(-2, 2, n)
            pts = np.asarray(p["x0"])[None] + t[:, None] * tan[None]
        elif self.kind == "circle":
            th = np.linspace(0, 2 * np.pi, n)
            pts = np.asarray(p["c"])[None] + p["r"] * np.c_[np.cos(th), np.sin(th)]
        else:
            x = np.linspace(extent[0], extent[1], n)
            pts = np.c_[x, p["y0"] + p["A"] * np.sin(p["k"] * x + p["ph"])]
        return pts[domain.contains(pts)]

    def segments(self, domain: Domain, n: int = 60):
        """Polyline segments of the interface inside the domain (for mesh alignment)."""
        pts = self.curve_points(domain, 4000)
        if len(pts) < 2:
            return np.zeros((0, 2, 2))
        # split into connected runs, subsample to n points
        gaps = np.where(np.linalg.norm(np.diff(pts, axis=0), axis=1) > 5 * np.median(np.linalg.norm(np.diff(pts, axis=0), axis=1)))[0]
        runs = np.split(pts, gaps + 1)
        segs = []
        for r in runs:
            if len(r) < 3:
                continue
            idx = np.linspace(0, len(r) - 1, max(int(n * len(r) / len(pts)), 2)).astype(int)
            q = r[idx]
            if self.kind != "line":
                q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-6]]
            for a, b in zip(q[:-1], q[1:]):
                if domain.geometry.contains(LineString([a, b])):
                    segs.append([a, b])
        return np.asarray(segs).reshape(-1, 2, 2)


@dataclass
class FieldSpec:
    smooth: str = "wave"  # 'wave' | 'poly' | 'const' | 'rough'
    interfaces: list = field(default_factory=list)
    smooth_amp: float = 1.0

    def _s(self, X):
        x, y = X[:, 0], X[:, 1]
        a = self.smooth_amp
        if self.smooth == "wave":
            return a * (0.5 * np.sin(2 * np.pi * x) * np.cos(np.pi * y) + 0.3 * y)
        if self.smooth == "poly":
            return a * (0.5 + x - 0.8 * y + 0.7 * x * y - 0.5 * x**2 + 0.3 * y**3)
        if self.smooth == "const":
            return np.zeros(len(X))
        if self.smooth == "rough":
            return a * 0.5 * (np.sin(6 * np.pi * x) * np.sin(6 * np.pi * y))
        raise ValueError(self.smooth)

    def _gs(self, X):
        x, y = X[:, 0], X[:, 1]
        a = self.smooth_amp
        if self.smooth == "wave":
            return np.stack([a * 0.5 * 2 * np.pi * np.cos(2 * np.pi * x) * np.cos(np.pi * y),
                             a * (-0.5 * np.pi * np.sin(2 * np.pi * x) * np.sin(np.pi * y) + 0.3)], 1)
        if self.smooth == "poly":
            return np.stack([a * (1 + 0.7 * y - x), a * (-0.8 + 0.7 * x + 0.9 * y**2)], 1)
        if self.smooth == "const":
            return np.zeros((len(X), 2))
        if self.smooth == "rough":
            return np.stack([a * 0.5 * 6 * np.pi * np.cos(6 * np.pi * x) * np.sin(6 * np.pi * y),
                             a * 0.5 * 6 * np.pi * np.sin(6 * np.pi * x) * np.cos(6 * np.pi * y)], 1)
        raise ValueError(self.smooth)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        f = self._s(X)
        for itf in self.interfaces:
            ph = itf.phi(X)
            f = f + itf.jump * (ph > 0) + itf.slope * np.maximum(ph, 0)
        return f

    def grad(self, X: np.ndarray) -> np.ndarray:
        g = self._gs(X)
        for itf in self.interfaces:
            ph = itf.phi(X)
            g = g + (itf.slope * (ph > 0))[:, None] * itf.grad_phi(X)
        return g

    def dist_to_interfaces(self, domain: Domain, X: np.ndarray) -> np.ndarray:
        from scipy.spatial import cKDTree

        if not self.interfaces:
            return np.full(len(X), np.inf)
        pts = np.vstack([i.curve_points(domain) for i in self.interfaces])
        return cKDTree(pts).query(X)[0]


# -------------------------------------------------------------------------------------------- scenarios
def standard_field(kind: str, jump: float = 1.0, slope: float = 2.0, angle: float = 0.5, smooth: str = "wave") -> FieldSpec:
    """Named scenarios used in Experiments 1-3."""
    c = np.array([0.5, 0.5])
    if kind == "smooth":
        return FieldSpec(smooth)
    if kind == "step":
        return FieldSpec(smooth, [Interface("line", dict(x0=c, angle=angle), jump=jump)])
    if kind == "kink":
        return FieldSpec(smooth, [Interface("line", dict(x0=c, angle=angle), slope=slope)])
    if kind == "mixed":
        return FieldSpec(smooth, [Interface("line", dict(x0=c + [-0.15, 0], angle=angle), jump=jump),
                                  Interface("circle", dict(c=c + [0.15, 0.1], r=0.2), slope=slope)])
    if kind == "curved_step":
        return FieldSpec(smooth, [Interface("sine", dict(y0=0.5, A=0.15, k=2 * np.pi, ph=0.0), jump=jump)])
    if kind == "multi_step":
        return FieldSpec(smooth, [Interface("line", dict(x0=c + [-0.2, 0], angle=angle), jump=jump),
                                  Interface("line", dict(x0=c + [0.2, 0], angle=angle + 0.4), jump=-jump)])
    raise ValueError(kind)


@dataclass
class SyntheticCase:
    domain: Domain
    spec: FieldSpec
    mesh: Mesh
    X: np.ndarray  # observation locations
    y: np.ndarray  # noisy observations (N,)
    f_obs: np.ndarray
    sigma: float
    Xtest: np.ndarray
    ftest: np.ndarray
    gtest: np.ndarray
    seed: int
    meta: dict


def build_mesh(domain: Domain, spec: FieldSpec, n_tri: int = 1500, align: str = "unaligned", min_angle=25.0) -> Mesh:
    """align: 'unaligned' (generic CDT) | 'aligned' (interface segments are mesh edges) | 'adaptive' (refined near interface)."""
    from ..geometry.mesh_refinement import mesh_with_target_triangles

    if align == "aligned" and spec.interfaces:
        segs = np.vstack([i.segments(domain) for i in spec.interfaces])
        a = domain.area / (0.5 * n_tri)
        lo, hi = a / 4, a * 4
        for _ in range(10):  # bisection on max_area to hit n_tri
            mid = np.sqrt(lo * hi)
            m = triangulate_domain(domain, max_area=mid, min_angle=min_angle, constraint_segments=segs)
            if abs(m.n_tris / n_tri - 1) < 0.1:
                break
            lo, hi = (mid, hi) if m.n_tris > n_tri else (lo, mid)
            lo, hi = (lo, hi)
            if m.n_tris > n_tri:
                lo = mid
            else:
                hi = mid
        return m
    m = mesh_with_target_triangles(domain, n_tri, min_angle)
    if align == "adaptive" and spec.interfaces:
        from ..geometry.mesh_refinement import refine_by_indicator

        for _ in range(2):
            cen = m.verts[m.tris].mean(1)
            d = spec.dist_to_interfaces(domain, cen)
            ind = -d
            m = refine_by_indicator(m, ind, frac=0.15, min_angle=min_angle)
    return m


def sample_points(domain: Domain, n: int, rng, density: str = "uniform", holes_missing: int = 0) -> np.ndarray:
    minx, miny, maxx, maxy = domain.geometry.bounds
    pts = []
    while sum(len(p) for p in pts) < n:
        c = np.c_[rng.uniform(minx, maxx, 4 * n), rng.uniform(miny, maxy, 4 * n)]
        c = c[domain.contains(c)]
        if density == "gradient":  # density increasing with x
            keep = rng.uniform(size=len(c)) < (0.15 + 0.85 * (c[:, 0] - minx) / (maxx - minx))
            c = c[keep]
        pts.append(c)
    X = np.vstack(pts)[:n]
    for _ in range(holes_missing):  # missing contiguous regions (data gaps)
        ctr = X[rng.integers(len(X))]
        X = X[np.linalg.norm(X - ctr, axis=1) > 0.1]
    return X


def make_case(domain_kind="holes", field_kind="step", seed=0, n_obs=4000, sigma=0.1, n_tri=1500, align="unaligned",
              jump=1.0, slope=2.0, angle=0.5, smooth="wave", density="uniform", gaps=0, n_holes=3,
              domain: Domain | None = None, n_test=6000) -> SyntheticCase:
    rng = np.random.default_rng(seed)
    dom = domain or make_domain(domain_kind, seed, n_holes)
    spec = standard_field(field_kind, jump, slope, angle, smooth)
    mesh = build_mesh(dom, spec, n_tri, align)
    X = sample_points(dom, n_obs, rng, density, gaps)
    f = spec(X)
    y = f + sigma * rng.normal(size=len(X))
    Xt = sample_points(dom, n_test, np.random.default_rng(seed + 10_000))
    return SyntheticCase(dom, spec, mesh, X, y, f, sigma, Xt, spec(Xt), spec.grad(Xt), seed,
                         dict(domain_kind=domain_kind, field_kind=field_kind, n_obs=n_obs, sigma=sigma, n_tri=mesh.n_tris,
                              align=align, jump=jump, slope=slope, angle=angle, smooth=smooth, density=density, gaps=gaps))

