"""Conforming constrained-Delaunay triangulation of planar domains with holes + Mesh data structure."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon

from .polygon import Domain


@dataclass
class Mesh:
    """Triangular mesh with edge connectivity.

    Orientation: all triangles are counter-clockwise.
    Interior edge ``e`` has two incident triangles ``(T+, T-) = edge_tris[e]``; ``(p_e, q_e)`` is the
    edge oriented counter-clockwise *in T+*; ``tangent = (q-p)/l`` and the unit normal
    ``n_e = (t_y, -t_x)`` points *out of T+ into T-*.
    """

    verts: np.ndarray  # (nv, 2)
    tris: np.ndarray  # (M, 3) int
    domain: Domain | None = None
    # derived (filled in __post_init__)
    areas: np.ndarray = field(init=False)
    grad_bary: np.ndarray = field(init=False)  # (M, 3, 2)
    edges: np.ndarray = field(init=False)  # (E, 2) vertex ids (sorted)
    edge_tris: np.ndarray = field(init=False)  # (E, 2), -1 for boundary
    edge_pq: np.ndarray = field(init=False)  # (E, 2) oriented vertex ids in T+
    interior: np.ndarray = field(init=False)  # indices of interior edges
    boundary: np.ndarray = field(init=False)
    lengths: np.ndarray = field(init=False)
    normals: np.ndarray = field(init=False)  # (E, 2)
    tangents: np.ndarray = field(init=False)
    midpoints: np.ndarray = field(init=False)

    def __post_init__(self):
        self.verts = np.asarray(self.verts, float)
        self.tris = np.asarray(self.tris, np.int64).copy()
        self._orient()
        self._geometry()
        self._edges()

    # -- construction helpers -------------------------------------------------
    def _orient(self):
        v = self.verts[self.tris]
        a = 0.5 * ((v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1]) - (v[:, 1, 1] - v[:, 0, 1]) * (v[:, 2, 0] - v[:, 0, 0]))
        flip = a < 0
        self.tris[flip] = self.tris[flip][:, [0, 2, 1]]

    def _geometry(self):
        v = self.verts[self.tris]  # (M,3,2)
        x, y = v[..., 0], v[..., 1]
        a2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (y[:, 1] - y[:, 0]) * (x[:, 2] - x[:, 0])
        self.areas = 0.5 * a2
        g = np.zeros((len(self.tris), 3, 2))
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            with np.errstate(divide="ignore", invalid="ignore"):
                g[:, i, 0] = (y[:, j] - y[:, k]) / a2
                g[:, i, 1] = (x[:, k] - x[:, j]) / a2
        self.grad_bary = g

    def _edges(self):
        M = len(self.tris)
        # directed local edges: local edge i is (v_i -> v_{i+1}), opposite vertex (i+2)
        d0 = np.stack([self.tris[:, 0], self.tris[:, 1]], 1)
        d1 = np.stack([self.tris[:, 1], self.tris[:, 2]], 1)
        d2 = np.stack([self.tris[:, 2], self.tris[:, 0]], 1)
        directed = np.concatenate([d0, d1, d2], 0)  # (3M, 2); row = i*M + t
        tid = np.tile(np.arange(M), 3)
        key = np.sort(directed, axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        E = len(uniq)
        et = -np.ones((E, 2), np.int64)
        pq = np.zeros((E, 2), np.int64)
        count = np.zeros(E, np.int64)
        for r in range(3 * M):
            e = inv[r]
            if count[e] == 0:
                et[e, 0] = tid[r]
                pq[e] = directed[r]
            elif count[e] == 1:
                et[e, 1] = tid[r]
            else:
                raise ValueError("non-manifold mesh: edge shared by >2 triangles")
            count[e] += 1
        self.edges, self.edge_tris, self.edge_pq = uniq, et, pq
        self.interior = np.where(et[:, 1] >= 0)[0]
        self.boundary = np.where(et[:, 1] < 0)[0]
        p, q = self.verts[pq[:, 0]], self.verts[pq[:, 1]]
        d = q - p
        self.lengths = np.linalg.norm(d, axis=1)
        self.tangents = d / self.lengths[:, None]
        self.normals = np.stack([self.tangents[:, 1], -self.tangents[:, 0]], 1)
        self.midpoints = 0.5 * (p + q)

    # -- queries --------------------------------------------------------------
    @property
    def n_tris(self) -> int:
        return len(self.tris)

    @property
    def n_verts(self) -> int:
        return len(self.verts)

    def barycentric(self, tri_idx: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Barycentric coords of points X (n,2) in triangles tri_idx (n,)."""
        v0 = self.verts[self.tris[tri_idx]]  # (n,3,2)
        g = self.grad_bary[tri_idx]  # (n,3,2)
        return 1.0 + np.einsum("nmk,nmk->nm", g, X[:, None, :] - v0)

    def edge_height(self) -> np.ndarray:
        """h_e = (A+ + A-)/l_e for interior edges, A+/l_e... for boundary edges (A+ / l_e)."""
        A = self.areas
        Ap = A[self.edge_tris[:, 0]]
        Am = np.where(self.edge_tris[:, 1] >= 0, A[np.maximum(self.edge_tris[:, 1], 0)], 0.0)
        return (Ap + Am) / self.lengths * np.where(self.edge_tris[:, 1] >= 0, 1.0, 2.0)

    def trifinder(self):
        import matplotlib.tri as mtri

        if not hasattr(self, "_tf"):
            self._tf = mtri.Triangulation(self.verts[:, 0], self.verts[:, 1], self.tris).get_trifinder()
        return self._tf

    def locate(self, X: np.ndarray) -> np.ndarray:
        """Triangle index containing each point (-1 if outside the meshed domain)."""
        return np.asarray(self.trifinder()(X[:, 0], X[:, 1]))

    def tri_adjacency_edges(self):
        """Pairs of interior edges sharing a triangle (for the connectivity regulariser)."""
        pos = -np.ones(len(self.edges), np.int64)
        pos[self.interior] = np.arange(len(self.interior))
        M = len(self.tris)
        # triangle -> interior edges
        tri_edges = [[] for _ in range(M)]
        for ie, e in enumerate(self.interior):
            for t in self.edge_tris[e]:
                tri_edges[t].append(ie)
        pairs = set()
        for lst in tri_edges:
            for a in range(len(lst)):
                for b in range(a + 1, len(lst)):
                    pairs.add((min(lst[a], lst[b]), max(lst[a], lst[b])))
        return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)

    def transformed(self, R: np.ndarray, t: np.ndarray) -> "Mesh":
        """Rigidly transformed copy (x -> x R^T + t)."""
        return Mesh(self.verts @ R.T + t, self.tris.copy(), None)


def triangulate_domain(domain: Domain, max_area: float | None = None, min_angle: float | None = 25.0,
                       extra_points: np.ndarray | None = None, constraint_segments: np.ndarray | None = None) -> Mesh:
    """Constrained Delaunay triangulation (Shewchuk's Triangle via the ``triangle`` package).

    The polygon boundaries and the boundaries of all interior holes are *segments* of the PSLG, so
    they are preserved as unions of mesh edges; the holes are carved out. ``min_angle`` (degrees)
    and ``max_area`` request Ruppert refinement (Steiner points are only added on segments when
    needed, never removing the constraint). ``extra_points`` are inserted as vertices if inside.
    """
    import triangle as tr

    verts, segs, holes = [], [], []
    for poly in domain.polygons:
        rings = [np.asarray(poly.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in poly.interiors]
        for r_i, ring in enumerate(rings):
            base = len(verts)
            verts.extend(ring.tolist())
            n = len(ring)
            segs.extend([[base + i, base + (i + 1) % n] for i in range(n)])
            if r_i > 0:
                holes.append(Polygon(ring).representative_point().coords[0])
    verts = np.asarray(verts, float)
    if extra_points is not None and len(extra_points):
        ins = domain.contains(extra_points)
        verts = np.vstack([verts, np.asarray(extra_points)[ins]])
    segs = list(segs)
    if constraint_segments is not None and len(constraint_segments):
        # interior constraint segments (e.g. mesh aligned with a known/estimated interface); assumed inside the domain
        cs = np.asarray(constraint_segments, float).reshape(-1, 2, 2)
        verts_l = [tuple(v) for v in np.asarray(verts)]
        index = {tuple(np.round(v, 12)): i for i, v in enumerate(verts_l)}
        vlist = list(map(list, np.asarray(verts)))

        def vid(pt):
            key = tuple(np.round(pt, 12))
            if key not in index:  # endpoints coinciding with existing vertices are reused (Triangle crashes on duplicates)
                index[key] = len(vlist)
                vlist.append(list(pt))
            return index[key]

        for a, b in cs:
            segs.append([vid(a), vid(b)])
        verts = np.asarray(vlist, float)
    pslg = {"vertices": verts, "segments": np.asarray(segs, np.int32)}
    if holes:
        pslg["holes"] = np.asarray(holes, float)
    opts = "p"
    if min_angle:
        opts += f"q{min_angle:g}"
    if max_area:
        opts += f"a{max_area:.12f}"
    t = tr.triangulate(pslg, opts)
    return Mesh(t["vertices"], t["triangles"], domain)


def uniform_refine(mesh: Mesh) -> Mesh:
    """One level of red (1->4) refinement; exactly preserves boundary polylines and holes."""
    nv = mesh.n_verts
    edge_id = {tuple(e): i for i, e in enumerate(mesh.edges)}
    mids = 0.5 * (mesh.verts[mesh.edges[:, 0]] + mesh.verts[mesh.edges[:, 1]])
    verts = np.vstack([mesh.verts, mids])
    new = []
    for a, b, c in mesh.tris:
        ab = nv + edge_id[tuple(sorted((a, b)))]
        bc = nv + edge_id[tuple(sorted((b, c)))]
        ca = nv + edge_id[tuple(sorted((c, a)))]
        new += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return Mesh(verts, np.asarray(new), mesh.domain)
