"""Connected candidate interface region extraction from training-derived edge evidence."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..geometry.triangulation import Mesh


@dataclass
class InterfaceRegion:
    """Connected group of interior mesh edges sharing vertices."""

    region_id: int
    edge_indices: np.ndarray
    n_edges: int
    total_length: float
    mean_score: float
    centroid: np.ndarray


def build_edge_adjacency(mesh: Mesh) -> csr_matrix:
    """Build sparse interior-edge vertex-sharing adjacency matrix (two edges adjacent if they share a vertex)."""
    ie = mesh.interior
    ne = len(ie)
    v_to_e: dict[int, list[int]] = {}
    for loc_e, ge in enumerate(ie):
        u, v = int(mesh.edges[ge, 0]), int(mesh.edges[ge, 1])
        v_to_e.setdefault(u, []).append(loc_e)
        v_to_e.setdefault(v, []).append(loc_e)
    rows, cols = [], []
    for lst in v_to_e.values():
        if len(lst) < 2:
            continue
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                rows.extend([lst[i], lst[j]])
                cols.extend([lst[j], lst[i]])
    data = np.ones(len(rows), dtype=np.int8)
    return csr_matrix((data, (rows, cols)), shape=(ne, ne))


def extract_interface_regions(
    mesh: Mesh,
    edge_scores: np.ndarray,
    active_mask: np.ndarray | None = None,
    top_frac: float = 0.08,
    min_edges: int = 3,
    max_regions: int = 12,
    adj: csr_matrix | None = None,
) -> list[InterfaceRegion]:
    """Identify connected edge components sorted by total length * mean score."""
    scores = np.asarray(edge_scores, dtype=np.float64)
    ie = mesh.interior
    ne = len(ie)
    if active_mask is None:
        k = max(min_edges, int(round(top_frac * ne)))
        mask = np.zeros(ne, dtype=bool)
        mask[np.argsort(scores)[::-1][:k]] = True
    else:
        mask = np.asarray(active_mask, dtype=bool)

    idx = np.where(mask)[0]
    if len(idx) < min_edges:
        return []
    if adj is None:
        adj = build_edge_adjacency(mesh)
    sub = adj[idx][:, idx]
    n_comp, labels = connected_components(sub, directed=False)
    ell = mesh.lengths[ie]
    mid = mesh.midpoints[ie]

    regs = []
    for c in range(n_comp):
        loc = idx[labels == c]
        if len(loc) < min_edges:
            continue
        tl = float(np.sum(ell[loc]))
        ms = float(np.mean(scores[loc]))
        regs.append(InterfaceRegion(
            region_id=-1,
            edge_indices=np.sort(loc),
            n_edges=int(len(loc)),
            total_length=tl,
            mean_score=ms,
            centroid=np.mean(mid[loc], axis=0),
        ))
    regs.sort(key=lambda r: r.total_length * max(r.mean_score, 0.0), reverse=True)
    regs = regs[:max_regions]
    for ri, r in enumerate(regs):
        r.region_id = ri
    return regs

