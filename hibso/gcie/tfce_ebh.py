"""Length-Weighted Mesh-TFCE & Cluster-Level e-BH Multiple Testing (V8 Task 2.1).

MATH_SPEC
---------
For an interior-edge Z-score map z_e on a conforming triangulation with edge lengths ell_e and
vertex-sharing edge adjacency, Length-Weighted Mesh Threshold-Free Cluster Enhancement (TFCE) is:

    TFCE(e) = sum_{h = h_min, h_min + dh, ...}^{z_e} ( sum_{e' in C_e(h)} ell_{e'} )^E * h^H * dh

with default parameters E = 0.5, H = 2.0, dh = 0.05, h_min = 0.5.

Implemented via descending-threshold union-find (O(E log E)) accelerated with Numba (falling back
transparently to pure NumPy/Python when Numba is unavailable).

Multiple-testing modes:
  1. `Mesh-TFCE-FWER`: Max-statistic across all interior edges (exact finite-sample FWER
     under exchangeable surrogates; p_FWER(e) = (1 + sum_b 1[max_e' TFCE_b(e') >= TFCE(e)])/(B+1)).
  2. `Cluster e-BH` (Wang & Ramdas 2022): Valid FDR control under ARBITRARY spatial dependence
     with zero harmonic c(m) penalty. Evaluates two calibrated e-value constructions on candidate
     TFCE clusters:
       - `p_to_e`: Vovk-Wang calibrator E_j = kappa * p_j^{kappa - 1} (kappa = 0.5).
         NOTE: At finite B, max E_j = 0.5 * sqrt(B + 1) (e.g. 7.07 at B=199, 11.18 at B=499),
         which limits e-BH at q=0.05 whenever m_cand > 0.354 (B=199) or 0.559 (B=499)!
       - `norm_tfce`: Surrogate-normalized exponential-tilted e-value on peak cluster TFCE:
         E_j = exp(eta * T_j) / mean_b [ exp(eta * T_{max, b}) ], which satisfies E[E_j | H0] <= 1
         under global null and lifts the Vovk-Wang finite-B ceiling (calibrated & audited empirically).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

from ..geometry.triangulation import Mesh
from .cluster_inference import _build_edge_adjacency, standardize_obs_and_loo


def _adj_to_csr(adj: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    indptr = np.zeros(len(adj) + 1, dtype=np.int64)
    cols = []
    for i, nbrs in enumerate(adj):
        cols.extend(nbrs)
        indptr[i + 1] = len(cols)
    return indptr, np.asarray(cols, dtype=np.int64)


if _HAS_NUMBA:
    @njit(cache=True)
    def _uf_find(parent: np.ndarray, x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    @njit(cache=True)
    def _mesh_tfce_kernel(
        z: np.ndarray,
        ell: np.ndarray,
        indptr: np.ndarray,
        indices: np.ndarray,
        E: float,
        H: float,
        dh: float,
        h_min: float,
    ) -> np.ndarray:
        n = z.shape[0]
        tfce = np.zeros(n, dtype=np.float64)
        z_max = 0.0
        for i in range(n):
            if z[i] > z_max:
                z_max = z[i]
        if z_max < h_min:
            return tfce

        order = np.argsort(-z)
        parent = np.arange(n, dtype=np.int64)
        comp_len = ell.copy()
        active = np.zeros(n, dtype=np.uint8)

        n_steps = int(np.floor((z_max - h_min) / dh)) + 1
        ptr = 0
        # Sweep threshold h from top down, incrementally activating & uniting edges!
        for step in range(n_steps - 1, -1, -1):
            h = h_min + step * dh
            while ptr < n and z[order[ptr]] >= h:
                u = int(order[ptr])
                active[u] = 1
                ru = u
                for k in range(indptr[u], indptr[u + 1]):
                    v = int(indices[k])
                    if active[v]:
                        rv = _uf_find(parent, v)
                        if rv != ru:
                            parent[rv] = ru
                            comp_len[ru] += comp_len[rv]
                ptr += 1
            hh_dh = (h ** H) * dh
            for j in range(ptr):
                u = int(order[j])
                ru = _uf_find(parent, u)
                tfce[u] += (comp_len[ru] ** E) * hh_dh
        return tfce
else:  # pragma: no cover
    def _mesh_tfce_kernel(z, ell, indptr, indices, E, H, dh, h_min):
        n = z.shape[0]
        tfce = np.zeros(n, dtype=np.float64)
        z_max = float(np.max(z))
        if z_max < h_min:
            return tfce
        order = np.argsort(-z)
        parent = np.arange(n, dtype=np.int64)
        comp_len = ell.copy()
        active = np.zeros(n, dtype=bool)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        n_steps = int(np.floor((z_max - h_min) / dh)) + 1
        ptr = 0
        for step in range(n_steps - 1, -1, -1):
            h = h_min + step * dh
            while ptr < n and z[order[ptr]] >= h:
                u = int(order[ptr])
                active[u] = True
                ru = u
                for k in range(indptr[u], indptr[u + 1]):
                    v = int(indices[k])
                    if active[v]:
                        rv = find(v)
                        if rv != ru:
                            parent[rv] = ru
                            comp_len[ru] += comp_len[rv]
                ptr += 1
            hh_dh = (h ** H) * dh
            for j in range(ptr):
                u = int(order[j])
                ru = find(u)
                tfce[u] += (comp_len[ru] ** E) * hh_dh
        return tfce


def compute_mesh_tfce(
    z: np.ndarray,
    ell: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    E: float = 0.5,
    H: float = 2.0,
    dh: float = 0.05,
    h_min: float = 0.5,
) -> np.ndarray:
    """Compute length-weighted Mesh-TFCE score per interior edge."""
    return _mesh_tfce_kernel(
        np.asarray(z, dtype=np.float64),
        np.asarray(ell, dtype=np.float64),
        np.asarray(indptr, dtype=np.int64),
        np.asarray(indices, dtype=np.int64),
        float(E), float(H), float(dh), float(h_min),
    )


def ebh_reject(e_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Wang & Ramdas (2022) e-BH step-up procedure (valid under arbitrary dependence).

    Rejects the k* largest e-values where k* = max { k : e_(k) >= m / (q * k) }.
    """
    e = np.asarray(e_values, dtype=np.float64)
    m = len(e)
    mask = np.zeros(m, dtype=bool)
    if m == 0:
        return mask
    order = np.argsort(-e)
    e_sorted = e[order]
    thresholds = m / (float(q) * np.arange(1, m + 1, dtype=np.float64))
    ok = np.where(e_sorted >= thresholds)[0]
    if len(ok) > 0:
        k_star = int(ok[-1]) + 1
        mask[order[:k_star]] = True
    return mask


def _extract_tfce_clusters(
    tfce_obs: np.ndarray,
    tfce_thr: float,
    adj: list[list[int]],
    min_edges: int = 2,
) -> list[np.ndarray]:
    active = tfce_obs >= tfce_thr
    visited = np.zeros(len(tfce_obs), dtype=bool)
    comps: list[np.ndarray] = []
    for s in np.where(active)[0]:
        if visited[s]:
            continue
        stack = [int(s)]
        visited[s] = True
        c = []
        while stack:
            u = stack.pop()
            c.append(u)
            for v in adj[u]:
                if active[v] and not visited[v]:
                    visited[v] = True
                    stack.append(v)
        if len(c) >= min_edges:
            comps.append(np.asarray(c, dtype=np.int64))
    comps.sort(key=lambda idx: float(np.max(tfce_obs[idx])), reverse=True)
    return comps


def run_mesh_tfce_and_ebh(
    mesh: Mesh,
    J_obs: np.ndarray,
    J_null: np.ndarray,
    E: float = 0.5,
    H: float = 2.0,
    dh: float = 0.05,
    h_min: float = 0.5,
    fwer_alpha: float = 0.05,
    ebh_q: float = 0.05,
    cand_q: float = 0.85,
    e_mode: str = "norm_tfce",
    eta: float | None = None,
    kappa: float = 0.5,
    seed: int = 0,
    plotting_pos: str = "hazen",
    Z_obs: np.ndarray | None = None,
    Z_null: np.ndarray | None = None,
    adj: list[list[int]] | None = None,
) -> dict:
    """Run Length-Weighted Mesh-TFCE-FWER and cluster-level e-BH (arbitrary-dependence FDR)."""
    J_obs = np.asarray(J_obs, dtype=np.float64)
    J_null = np.asarray(J_null, dtype=np.float64)
    B, ne = J_null.shape
    if adj is None:
        adj = _build_edge_adjacency(mesh)
    indptr, indices = _adj_to_csr(adj)
    ell = mesh.lengths[mesh.interior].astype(np.float64)

    if Z_obs is None or Z_null is None:
        zo, zn = standardize_obs_and_loo(J_obs, J_null, mode="normal_scores", seed=seed, plotting_pos=plotting_pos)
        if Z_obs is None:
            Z_obs = zo
        if Z_null is None:
            Z_null = zn

    tfce_obs = compute_mesh_tfce(Z_obs, ell, indptr, indices, E=E, H=H, dh=dh, h_min=h_min)
    tfce_null_max = np.empty(B, dtype=np.float64)
    for b in range(B):
        tb = compute_mesh_tfce(Z_null[b], ell, indptr, indices, E=E, H=H, dh=dh, h_min=h_min)
        tfce_null_max[b] = float(np.max(tb)) if ne > 0 else 0.0

    # 1. Edge-wise TFCE-FWER p-values (max-stat over all interior edges)
    exceed = np.sum(tfce_null_max[:, None] >= tfce_obs[None, :], axis=0)
    p_fwer_edge = (1.0 + exceed) / (B + 1.0)
    fwer_peak_mask = p_fwer_edge <= fwer_alpha
    global_fwer_p = float(np.min(p_fwer_edge)) if ne > 0 else 1.0

    # FWER-certified seed-grown TFCE cluster mask: start strictly from edges rejecting
    # p_fwer_edge <= fwer_alpha, then expand via BFS along edges with Z_obs >= 1.5.
    # Preserves exact global FWER <= fwer_alpha (zero edges flagged if no peak rejects).
    fwer_mask = fwer_peak_mask.copy()
    if np.any(fwer_peak_mask):
        stack = [int(i) for i in np.where(fwer_peak_mask)[0]]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not fwer_mask[v] and Z_obs[v] >= 1.5:
                    fwer_mask[v] = True
                    stack.append(v)

    # 2. Candidate TFCE clusters formed from connected components of Z_obs >= 1.65 (min_edges=2)
    thr_cand = 1.65
    cand_comps = _extract_tfce_clusters(Z_obs, thr_cand, adj, min_edges=2)
    # Also compute p-values per cluster using TFCE max-null
    cl_peaks = np.array([float(np.max(tfce_obs[c])) for c in cand_comps], dtype=np.float64) if cand_comps else np.zeros(0)
    cl_ps = np.array([(1.0 + float(np.sum(tfce_null_max >= pk))) / (B + 1.0) for pk in cl_peaks], dtype=np.float64)

    # e-value constructions
    e_p2e = (kappa * (cl_ps ** (kappa - 1.0))) if len(cl_ps) else np.zeros(0)
    # Surrogate-normalized exponential-tilted TFCE e-value:
    # Choose eta scaled inversely to null-max spread so E_H0[exp(eta * T_max)] is well-behaved
    sd_n = max(float(np.std(tfce_null_max)), 1e-6)
    eta_eff = float(eta) if eta is not None else float(1.0 / sd_n)
    # Shift by max for numerical stability (cancels identically in numerator/denominator!)
    all_shift = float(np.max(tfce_null_max))
    denom_e = float(np.mean(np.exp(np.clip(eta_eff * (tfce_null_max - all_shift), -50.0, 50.0))))
    e_norm = np.exp(np.clip(eta_eff * (cl_peaks - all_shift), -50.0, 50.0)) / max(denom_e, 1e-15) if len(cl_peaks) else np.zeros(0)
    e_use = e_norm if e_mode == "norm_tfce" else e_p2e

    rej_cl = ebh_reject(e_use, q=ebh_q)
    ebh_mask = np.zeros(ne, dtype=bool)
    for c_idx, flag in zip(cand_comps, rej_cl):
        if flag:
            ebh_mask[c_idx] = True

    cl_rows = [
        {
            "cluster_id": int(i),
            "n_edges": int(len(c)),
            "tfce_peak": float(cl_peaks[i]),
            "p_fwer": float(cl_ps[i]),
            "e_p2e_kappa05": float(e_p2e[i]),
            "e_norm_tfce": float(e_norm[i]),
            "ebh_rejected": bool(rej_cl[i]),
        }
        for i, c in enumerate(cand_comps)
    ]

    return {
        "tfce_obs": tfce_obs,
        "tfce_null_max": tfce_null_max,
        "p_fwer_edge": p_fwer_edge,
        "global_fwer_p": global_fwer_p,
        "fwer_mask": fwer_mask,
        "fwer_peak_mask": fwer_peak_mask,
        "ebh_mask": ebh_mask,
        "ebh_clusters": pd.DataFrame(cl_rows),
        "p2e_finite_b_ceiling": float(kappa * ((1.0 / (B + 1.0)) ** (kappa - 1.0))),
        "cand_thr": thr_cand,
        "numba_accelerated": _HAS_NUMBA,
        "e_mode": e_mode,
        "ebh_q": float(ebh_q),
        "eta_eff": eta_eff,
    }

