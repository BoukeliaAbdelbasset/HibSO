"""Matched geometric control region generator (prevents region-size / boundary confounding)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..geometry.triangulation import Mesh
from ..interface_inference.interface_regions import InterfaceRegion, build_edge_adjacency


def _region_geom_vector(reg_edges: np.ndarray, geom_df: pd.DataFrame, ell: np.ndarray) -> np.ndarray:
    """Summary vector: [total_length, mean_area_sum, mean_local_density, mean_dist_outer, mean_dist_cavity]."""
    sub = geom_df.iloc[reg_edges]
    return np.array([
        float(np.sum(ell[reg_edges])),
        float(sub["area_sum"].mean()),
        float(sub["local_density"].mean()),
        float(sub["dist_outer_bdy"].mean()),
        float(sub["dist_cavity"].mean()),
    ], dtype=np.float64)


def _grow_connected_region(adj, seed_edge: int, target_size: int, forbidden: set[int], rng: np.random.Generator) -> np.ndarray | None:
    """Grow a random connected edge patch of exact size `target_size` avoiding `forbidden` edges."""
    if seed_edge in forbidden:
        return None
    chosen = [seed_edge]
    chosen_set = {seed_edge}
    frontier = set(int(j) for j in adj.indices[adj.indptr[seed_edge] : adj.indptr[seed_edge + 1]]) - forbidden - chosen_set
    while len(chosen) < target_size and frontier:
        cand = sorted(frontier)
        nxt = int(cand[int(rng.integers(0, len(cand)))])
        chosen.append(nxt)
        chosen_set.add(nxt)
        frontier.remove(nxt)
        nbrs = set(int(j) for j in adj.indices[adj.indptr[nxt] : adj.indptr[nxt + 1]])
        frontier |= (nbrs - forbidden - chosen_set)
    if len(chosen) < target_size:
        return None
    return np.sort(np.array(chosen, dtype=np.int64))


def generate_matched_control_regions(
    mesh: Mesh,
    geom_df: pd.DataFrame,
    candidate_regions: list[InterfaceRegion],
    edge_scores: np.ndarray,
    n_controls_per_region: int = 2,
    n_proposals: int = 30,
    seed: int = 0,
) -> tuple[list[InterfaceRegion], pd.DataFrame]:
    """Build connected control regions disjoint from candidates, matched on geometric descriptors."""
    rng = np.random.default_rng(seed)
    ie = mesh.interior
    ne = len(ie)
    ell = mesh.lengths[ie]
    mid = mesh.midpoints[ie]
    adj = build_edge_adjacency(mesh)

    forbidden = set()
    for r in candidate_regions:
        forbidden.update(int(e) for e in r.edge_indices)

    # Pre-scale feature std across all interior edges for balanced matching distance
    scale_vec = np.array([
        max(float(np.median(ell) * 3.0), 1e-4),
        max(float(geom_df["area_sum"].std()), 1e-6),
        max(float(geom_df["local_density"].std()), 1e-6),
        max(float(geom_df["dist_outer_bdy"].std()), 1e-6),
        max(float(geom_df["dist_cavity"].std()), 1e-6),
    ], dtype=np.float64)

    pool = np.array([e for e in range(ne) if e not in forbidden], dtype=np.int64)
    ctrl_regions: list[InterfaceRegion] = []
    match_rows = []
    cid = 0

    for reg in candidate_regions:
        if len(pool) < reg.n_edges:
            continue
        tgt_g = _region_geom_vector(reg.edge_indices, geom_df, ell)
        proposals = []
        for _ in range(n_proposals):
            sd_e = int(pool[int(rng.integers(0, len(pool)))])
            edges_c = _grow_connected_region(adj, sd_e, reg.n_edges, forbidden, rng)
            if edges_c is None:
                continue
            cg = _region_geom_vector(edges_c, geom_df, ell)
            dist = float(np.linalg.norm((cg - tgt_g) / scale_vec))
            proposals.append((dist, edges_c, cg))
        proposals.sort(key=lambda t: t[0])

        selected = []
        for dist, edges_c, cg in proposals:
            # Prefer distinct controls (low overlap)
            es = set(int(e) for e in edges_c)
            if any(len(es & set(int(x) for x in pe)) > 0.5 * len(es) for pe in selected):
                continue
            selected.append(edges_c)
            ctrl_regions.append(InterfaceRegion(
                region_id=cid,
                edge_indices=edges_c,
                n_edges=int(len(edges_c)),
                total_length=float(np.sum(ell[edges_c])),
                mean_score=float(np.mean(edge_scores[edges_c])),
                centroid=np.mean(mid[edges_c], axis=0),
            ))
            match_rows.append({
                "matched_to_region_id": int(reg.region_id),
                "control_region_id": int(cid),
                "match_geom_dist": dist,
                "cand_n_edges": int(reg.n_edges),
                "ctrl_n_edges": int(len(edges_c)),
                "cand_length": float(tgt_g[0]),
                "ctrl_length": float(cg[0]),
                "cand_density": float(tgt_g[2]),
                "ctrl_density": float(cg[2]),
                "cand_dist_cavity": float(tgt_g[4]),
                "ctrl_dist_cavity": float(cg[4]),
            })
            cid += 1
            if len(selected) >= n_controls_per_region:
                break

    return ctrl_regions, pd.DataFrame(match_rows)

