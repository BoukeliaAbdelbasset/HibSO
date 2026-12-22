"""Powell-Sabin (PS6) refinement of a triangulation.

Each macro triangle is split into six sub-triangles by joining its incenter to its three vertices and to
the three edge points (the points where the segments joining incenters of neighbouring triangles cross the
shared edge). Powell-Sabin (1977, doi:10.1145/355759.355761) showed that the space of C^1 quadratic splines on
this refinement has a locally supported, partition-of-unity (B-spline-like) basis and interpolates
vertex values and gradients.

*Implementation note.* DASSO represents the field in the broken quadratic Bernstein-Bezier space on the PS6
sub-triangulation and *penalises* the jumps across sub-triangle edges that lie **inside** a macro triangle
with a large, fixed weight (``internal_edge_mask``). It therefore reproduces the PS-refined function space
only up to that penalty (it is not a hard-constrained PS B-spline basis). Edges of the macro triangulation
remain gated.
"""
from __future__ import annotations

import numpy as np

from ..geometry.triangulation import Mesh


def _incenters(mesh: Mesh) -> np.ndarray:
    v = mesh.verts[mesh.tris]
    a = np.linalg.norm(v[:, 1] - v[:, 2], axis=1)
    b = np.linalg.norm(v[:, 0] - v[:, 2], axis=1)
    c = np.linalg.norm(v[:, 0] - v[:, 1], axis=1)
    s = a + b + c
    return (a[:, None] * v[:, 0] + b[:, None] * v[:, 1] + c[:, None] * v[:, 2]) / s[:, None]


def powell_sabin_split(mesh: Mesh):
    """Return ``(refined_mesh, parent_tri, internal_edge_mask)``.

    ``internal_edge_mask[e]`` is True for refined-mesh edges strictly inside a macro triangle.
    Edge split points are the intersection of the incenter-incenter segment with the shared edge
    (midpoint of the edge for boundary edges, which is a valid PS choice).
    """
    nv = mesh.n_verts
    inc = _incenters(mesh)
    M = mesh.n_tris
    verts = [mesh.verts, inc]
    # edge points
    ep = np.zeros((len(mesh.edges), 2))
    for e in range(len(mesh.edges)):
        p, q = mesh.verts[mesh.edge_pq[e, 0]], mesh.verts[mesh.edge_pq[e, 1]]
        t0, t1 = mesh.edge_tris[e]
        if t1 < 0:
            ep[e] = 0.5 * (p + q)
            continue
        a, b = inc[t0], inc[t1]
        A = np.array([[q[0] - p[0], a[0] - b[0]], [q[1] - p[1], a[1] - b[1]]])
        try:
            s, _ = np.linalg.solve(A, a - p)
            ep[e] = p + np.clip(s, 0.1, 0.9) * (q - p)
        except np.linalg.LinAlgError:
            ep[e] = 0.5 * (p + q)
    verts.append(ep)
    V = np.vstack(verts)
    inc_id = nv + np.arange(M)
    edge_id = {tuple(e): nv + M + i for i, e in enumerate(mesh.edges)}
    tris, parent = [], []
    for t, (a, b, c) in enumerate(mesh.tris):
        eab = edge_id[tuple(sorted((a, b)))]
        ebc = edge_id[tuple(sorted((b, c)))]
        eca = edge_id[tuple(sorted((c, a)))]
        i = inc_id[t]
        for tri in ([a, eab, i], [eab, b, i], [b, ebc, i], [ebc, c, i], [c, eca, i], [eca, a, i]):
            tris.append(tri)
            parent.append(t)
    fine = Mesh(V, np.asarray(tris), mesh.domain)
    parent = np.asarray(parent)
    et = fine.edge_tris
    internal = (et[:, 1] >= 0) & (parent[np.maximum(et[:, 0], 0)] == parent[np.maximum(et[:, 1], 0)])
    return fine, parent, internal
