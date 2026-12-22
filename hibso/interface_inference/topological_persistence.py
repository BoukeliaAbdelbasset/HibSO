"""Multiscale H_0 topological persistence filtration over interior interface edges."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from ..geometry.triangulation import Mesh
from .interface_regions import build_edge_adjacency


def compute_edge_persistence(
    mesh: Mesh,
    edge_scores: np.ndarray,
    n_thresholds: int = 25,
    min_q: float = 0.70,
    max_q: float = 0.995,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Superlevel-set filtration G_tau = {e : score_e >= tau} tracking H_0 component persistence.

    Returns
    -------
    filtration_df : curve of (threshold, frac_active, n_components, total_length, largest_comp_edges)
    barcode_df : approximate (birth, death, lifetime, max_edges) for persistent connected components.
    """
    scores = np.asarray(edge_scores, dtype=np.float64)
    ie = mesh.interior
    ell = mesh.lengths[ie]
    adj = build_edge_adjacency(mesh)
    taus = np.quantile(scores, np.linspace(max_q, min_q, n_thresholds))

    filt_rows = []
    # Track components by seed representative edge index (union-find birth/merge tracking)
    comp_birth: dict[int, float] = {}
    comp_max_size: dict[int, int] = {}
    barcode_rows = []
    prev_rep_to_edges: dict[int, set[int]] = {}

    for tau in taus:
        idx = np.where(scores >= tau)[0]
        if len(idx) == 0:
            filt_rows.append({
                "threshold": float(tau), "frac_active": 0.0, "n_edges": 0,
                "n_components": 0, "total_length": 0.0, "largest_comp_edges": 0,
            })
            continue
        sub = adj[idx][:, idx]
        n_comp, labels = connected_components(sub, directed=False)
        sizes = [int(np.sum(labels == c)) for c in range(n_comp)]
        filt_rows.append({
            "threshold": float(tau),
            "frac_active": float(len(idx) / len(ie)),
            "n_edges": int(len(idx)),
            "n_components": int(n_comp),
            "total_length": float(np.sum(ell[idx])),
            "largest_comp_edges": int(max(sizes)),
        })

        # Track birth & merge death (elder rule: oldest birth survives, younger dies at tau)
        cur_rep_to_edges: dict[int, set[int]] = {}
        for c in range(n_comp):
            c_edges = set(int(e) for e in idx[labels == c])
            # Find which previous components overlap this new component
            overlaps = [rep for rep, pset in prev_rep_to_edges.items() if pset & c_edges]
            if not overlaps:
                rep = min(c_edges)
                comp_birth[rep] = float(tau)
                comp_max_size[rep] = len(c_edges)
            else:
                # Elder survives (highest birth threshold in superlevel filtration)
                overlaps.sort(key=lambda r: comp_birth[r], reverse=True)
                rep = overlaps[0]
                comp_max_size[rep] = max(comp_max_size[rep], len(c_edges))
                for dead in overlaps[1:]:
                    barcode_rows.append({
                        "component_rep": int(dead),
                        "birth": comp_birth[dead],
                        "death": float(tau),
                        "lifetime": float(comp_birth[dead] - tau),
                        "max_edges": int(comp_max_size[dead]),
                        "censored": False,
                    })
                    del comp_birth[dead]
                    del comp_max_size[dead]
            cur_rep_to_edges[rep] = c_edges
        prev_rep_to_edges = cur_rep_to_edges

    # Remaining surviving components at min threshold
    t_end = float(taus[-1])
    for rep, b in comp_birth.items():
        barcode_rows.append({
            "component_rep": int(rep),
            "birth": b,
            "death": t_end,
            "lifetime": float(b - t_end),
            "max_edges": int(comp_max_size[rep]),
            "censored": True,
        })

    filt_df = pd.DataFrame(filt_rows)
    bar_df = pd.DataFrame(barcode_rows)
    if len(bar_df):
        bar_df = bar_df.sort_values("lifetime", ascending=False).reset_index(drop=True)
    return filt_df, bar_df

