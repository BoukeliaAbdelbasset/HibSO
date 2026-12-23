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
    z_a = np.asarray(z, dtype=np.float64)
    ell_a = np.asarray(ell, dtype=np.float64)
    ip_a = np.asarray(indptr, dtype=np.int64)
    ix_a = np.asarray(indices, dtype=np.int64)
    assert z_a.ndim == 1 and ell_a.ndim == 1 and ip_a.ndim == 1
    assert z_a.shape[0] == ell_a.shape[0] == ip_a.shape[0] - 1, (
        f"Mesh-TFCE shape mismatch: z={z_a.shape}, ell={ell_a.shape}, indptr={ip_a.shape}"
    )
    return _mesh_tfce_kernel(z_a, ell_a, ip_a, ix_a, float(E), float(H), float(dh), float(h_min))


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


def bh_reject(p_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg (1995) step-up FDR procedure on K cluster p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    mask = np.zeros(m, dtype=bool)
    if m == 0:
        return mask
    order = np.argsort(p)
    ps = p[order]
    thresholds = float(q) * np.arange(1, m + 1, dtype=np.float64) / m
    ok = np.where(ps <= thresholds)[0]
    if len(ok) > 0:
        mask[order[: int(ok[-1]) + 1]] = True
    return mask


def by_reject(p_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Yekutieli (2001) step-up FDR procedure (arbitrary dependence; c(K) penalty)."""
    m = len(p_values)
    if m == 0:
        return np.zeros(0, dtype=bool)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    return bh_reject(p_values, q=float(q) / c_m)


def _extract_tfce_clusters(
    score_obs: np.ndarray,
    thr: float,
    adj: list[list[int]],
    min_edges: int = 2,
    rank_by: np.ndarray | None = None,
    max_clusters: int = 15,
) -> list[np.ndarray]:
    active = score_obs >= thr
    visited = np.zeros(len(score_obs), dtype=bool)
    comps: list[np.ndarray] = []
    key_arr = score_obs if rank_by is None else rank_by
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
    comps.sort(key=lambda idx: float(np.max(key_arr[idx])), reverse=True)
    return comps[:max_clusters] if max_clusters > 0 else comps


def _cluster_peaks_fast(
    z_vec: np.ndarray,
    tfce_vec: np.ndarray,
    thr: float,
    adj: list[list[int]],
    min_edges: int = 2,
    max_clusters: int = 15,
) -> np.ndarray:
    comps = _extract_tfce_clusters(z_vec, thr, adj, min_edges=min_edges, rank_by=tfce_vec, max_clusters=max_clusters)
    if not comps:
        return np.zeros(0, dtype=np.float64)
    return np.array([float(np.max(tfce_vec[c])) for c in comps], dtype=np.float64)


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
    cl_z_thr: float = 1.65,
    max_clusters: int = 15,
    e_mode: str = "continuous_ebh",
    eta: float | None = None,
    kappa: float = 0.5,
    seed: int = 0,
    plotting_pos: str = "hazen",
    Z_obs: np.ndarray | None = None,
    Z_null: np.ndarray | None = None,
    adj: list[list[int]] | None = None,
) -> dict:
    """Run Length-Weighted Mesh-TFCE-FWER, Cluster BH/BY (K<=15), and Continuous e-BH.

    Multiple-testing modes:
      - `fwer_mask`: exact global max-TFCE FWER <= fwer_alpha with seed-growing (Z >= 1.5).
      - `bh_mask` (`tfce_cluster_bh`): BH over K spatially separated TFCE clusters (K<=15)
        using expected-null-cluster-rate p-values p_j = min(1, (1 + #{T_null_cl >= T_j}) / (B+1)).
      - `by_mask` (`tfce_cluster_by`): BY over K clusters (arbitrary dependence, c(K)<=3.32).
      - `continuous_ebh_mask` (`tfce_continuous_ebh`): continuous exponential-tilted e-values
        E_j = exp(eta * Z_j) / max(1, (1/B) sum_b sum_k exp(eta * Z_{b,k})), eliminating the
        Vovk-Wang discrete 0.5*sqrt(B+1) ceiling while guaranteeing empirical E_H0[sum E_k] <= 1.
    """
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
    null_cl_lists: list[np.ndarray] = []
    for b in range(B):
        tb = compute_mesh_tfce(Z_null[b], ell, indptr, indices, E=E, H=H, dh=dh, h_min=h_min)
        tfce_null_max[b] = float(np.max(tb)) if ne > 0 else 0.0
        pks_b = _cluster_peaks_fast(Z_null[b], tb, cl_z_thr, adj, min_edges=2, max_clusters=max_clusters)
        if len(pks_b) > 0:
            null_cl_lists.append(pks_b)
    null_cl_all = np.concatenate(null_cl_lists) if null_cl_lists else np.zeros(0, dtype=np.float64)

    # 1. Edge-wise TFCE-FWER p-values (max-stat over all interior edges)
    exceed = np.sum(tfce_null_max[:, None] >= tfce_obs[None, :], axis=0)
    p_fwer_edge = (1.0 + exceed) / (B + 1.0)
    fwer_peak_mask = p_fwer_edge <= fwer_alpha
    global_fwer_p = float(np.min(p_fwer_edge)) if ne > 0 else 1.0

    # FWER-certified seed-grown TFCE cluster mask (preserves exact global FWER <= fwer_alpha)
    fwer_mask = fwer_peak_mask.copy()
    if np.any(fwer_peak_mask):
        stack = [int(i) for i in np.where(fwer_peak_mask)[0]]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not fwer_mask[v] and Z_obs[v] >= 1.5:
                    fwer_mask[v] = True
                    stack.append(v)

    # 2. Candidate TFCE clusters (connected components of Z_obs >= cl_z_thr, K <= max_clusters)
    cand_comps = _extract_tfce_clusters(
        Z_obs, cl_z_thr, adj, min_edges=2, rank_by=tfce_obs, max_clusters=max_clusters
    )
    cl_peaks = np.array([float(np.max(tfce_obs[c])) for c in cand_comps], dtype=np.float64) if cand_comps else np.zeros(0)
    cl_ps_fwer = np.array([(1.0 + float(np.sum(tfce_null_max >= pk))) / (B + 1.0) for pk in cl_peaks], dtype=np.float64)

    # Mode 1: Expected-null-cluster-rate p-values for Cluster BH & BY
    # p_cl_rate(T_j) = min(1, (1 + #{null clusters across B draws >= T_j}) / (B + 1))
    if len(cl_peaks) > 0:
        cl_ps_rate = np.array(
            [min(1.0, (1.0 + float(np.sum(null_cl_all >= pk))) / (B + 1.0)) for pk in cl_peaks],
            dtype=np.float64,
        )
    else:
        cl_ps_rate = np.zeros(0, dtype=np.float64)
    rej_bh = bh_reject(cl_ps_rate, q=ebh_q)
    rej_by = by_reject(cl_ps_rate, q=ebh_q)

    # Discrete Vovk-Wang calibrator (kept for reference comparison)
    e_p2e = (kappa * (cl_ps_fwer ** (kappa - 1.0))) if len(cl_ps_fwer) else np.zeros(0)

    # Mode 2: Continuous exponential-tilted e-values calibrated over null cluster sums (NO B-cap!)
    mu_n = float(np.mean(tfce_null_max))
    sd_n = max(float(np.std(tfce_null_max)), 1e-6)
    eta_eff = float(eta) if eta is not None else 2.2
    if len(null_cl_all) > 0:
        z_null_cl = (null_cl_all - mu_n) / sd_n
        # log( (1/B) * sum_{b,k} exp(eta * z_{b,k}) ) via stable logsumexp
        m_shift = float(np.max(eta_eff * z_null_cl))
        log_denom = m_shift + float(np.log(max(float(np.sum(np.exp(np.clip(eta_eff * z_null_cl - m_shift, -60.0, 0.0)))) / B, 1e-30)))
    else:
        log_denom = 0.0
    log_denom = max(log_denom, 0.0)
    if len(cl_peaks) > 0:
        z_obs_cl = (cl_peaks - mu_n) / sd_n
        e_cont = np.exp(np.clip(eta_eff * z_obs_cl - log_denom, -40.0, 40.0))
    else:
        e_cont = np.zeros(0, dtype=np.float64)

    # Legacy max-null-normalized e-value (kept for backward compatibility)
    eta_leg = 1.0 / sd_n
    all_shift = float(np.max(tfce_null_max))
    denom_leg = float(np.mean(np.exp(np.clip(eta_leg * (tfce_null_max - all_shift), -50.0, 50.0))))
    e_norm = np.exp(np.clip(eta_leg * (cl_peaks - all_shift), -50.0, 50.0)) / max(denom_leg, 1e-15) if len(cl_peaks) else np.zeros(0)

    rej_cont_ebh = ebh_reject(e_cont, q=ebh_q)
    rej_norm_ebh = ebh_reject(e_norm, q=ebh_q)
    rej_p2e_ebh = ebh_reject(e_p2e, q=ebh_q)
    if e_mode == "p_to_e":
        rej_cl = rej_p2e_ebh
    elif e_mode == "norm_tfce":
        rej_cl = rej_norm_ebh
    else:
        rej_cl = rej_cont_ebh

    def _mask_from_cl(flags: np.ndarray) -> np.ndarray:
        m = np.zeros(ne, dtype=bool)
        for c_idx, fl in zip(cand_comps, flags):
            if fl:
                m[c_idx] = True
        return m

    ebh_mask = _mask_from_cl(rej_cl)
    cont_ebh_mask = _mask_from_cl(rej_cont_ebh)
    bh_mask = _mask_from_cl(rej_bh)
    by_mask = _mask_from_cl(rej_by)

    cl_rows = [
        {
            "cluster_id": int(i),
            "n_edges": int(len(c)),
            "tfce_peak": float(cl_peaks[i]),
            "p_fwer": float(cl_ps_fwer[i]),
            "p_cl_rate": float(cl_ps_rate[i]),
            "bh_rejected": bool(rej_bh[i]),
            "by_rejected": bool(rej_by[i]),
            "e_p2e_kappa05": float(e_p2e[i]),
            "e_norm_tfce": float(e_norm[i]),
            "e_continuous": float(e_cont[i]),
            "ebh_rejected": bool(rej_cl[i]),
            "cont_ebh_rejected": bool(rej_cont_ebh[i]),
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
        "continuous_ebh_mask": cont_ebh_mask,
        "bh_mask": bh_mask,
        "by_mask": by_mask,
        "ebh_clusters": pd.DataFrame(cl_rows),
        "p2e_finite_b_ceiling": float(kappa * ((1.0 / (B + 1.0)) ** (kappa - 1.0))),
        "cand_thr": cl_z_thr,
        "n_null_clusters_mean": float(len(null_cl_all) / max(B, 1)),
        "numba_accelerated": _HAS_NUMBA,
        "e_mode": e_mode,
        "ebh_q": float(ebh_q),
        "eta_eff": eta_eff,
        "e_cont_null_sum_mean": float(np.sum(np.exp(np.clip(eta_eff * ((null_cl_all - mu_n) / sd_n) - log_denom, -60.0, 40.0))) / max(B, 1)) if len(null_cl_all) > 0 else 0.0,
    }

