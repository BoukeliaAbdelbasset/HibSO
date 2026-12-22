"""Exact additive grouped gene/pathway attribution of HiBSO-IE edge jumps.

MATH_SPEC
---------
Because the pooled squared jump across channels G decomposes identically as:

    ||H_e^(0) C||_F^2 = sum_{g=1}^{G} ||H_e^(0) c_g||_2^2 = sum_{m in Modules} E_{e,m},

the contribution fraction f_{e,m} = E_{e,m} / sum_{m'} E_{e,m'} is exact, non-negative,
and sums to 1.0 on every edge with non-zero jump energy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.hibso_l1 import HiBSOL1Fit


def compute_group_attribution(
    fit: HiBSOL1Fit,
    channel_names: list[str] | None = None,
    groups: dict[str, list[str]] | None = None,
    edge_indices: np.ndarray | None = None,
    dataset: str = "",
    sample: str = "",
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Decompose per-edge squared value-jump energy exactly across gene/channel groups."""
    ops = fit.ops
    ne, nq = ops.n_edges, ops.J.nq
    G = fit.C.shape[1]
    names = channel_names if channel_names is not None else [f"ch_{i}" for i in range(G)]
    assert len(names) == G, f"channel_names length {len(names)} != G={G}"

    if groups is None:
        groups = {name: [name] for name in names}

    name_to_idx = {nm: i for i, nm in enumerate(names)}
    H0C = (ops.J.H0 @ fit.C).reshape(ne, nq, G)
    ch_energy = np.sum(H0C**2, axis=1)  # (ne, G)
    tot_energy = np.sum(ch_energy, axis=1)  # (ne,)

    e_sel = np.arange(ne, dtype=np.int64) if edge_indices is None else np.asarray(edge_indices, dtype=np.int64)

    rows = []
    for gname, members in groups.items():
        idxs = [name_to_idx[m] for m in members if m in name_to_idx]
        if not idxs:
            continue
        ge = np.sum(ch_energy[e_sel][:, idxs], axis=1)
        frac = np.where(tot_energy[e_sel] > eps, ge / np.maximum(tot_energy[e_sel], eps), 0.0)
        for loc_i, e_idx in enumerate(e_sel):
            rows.append({
                "dataset": dataset,
                "sample": sample,
                "edge_idx": int(e_idx),
                "group": gname,
                "n_channels": len(idxs),
                "group_jump_energy": float(ge[loc_i]),
                "total_jump_energy": float(tot_energy[e_idx]),
                "group_energy_frac": float(frac[loc_i]),
            })
    return pd.DataFrame(rows)

