"""Cluster-level maximum-statistic permutation FWER inference (HiBSO v5.1).

MATH_SPEC
---------
Replaces under-resolved edge-level BY FDR with spatially connected cluster-mass max-statistic
FWER control (analogous to Maris & Oostenveld 2007 / Nichols & Holmes 2002 cluster permutation).

To avoid selection/scaling bias in the surrogate max distribution, each surrogate replicate b
is standardized via **leave-one-out** median and MAD computed across the remaining B-1 surrogates:

    Z_{b,e}^{LOO} = (J_{b,e} - med_{b' != b}(J_{b',e})) / (1.4826 * MAD_{b' != b}(J_{b',e}) + eps)

while the observed edge statistic uses all B surrogates:

    Z_{obs,e} = (J_{obs,e} - med_b(J_{b,e})) / (1.4826 * MAD_b(J_{b,e}) + eps).

For a prespecified cluster-forming threshold tau_z, form connected components C of interior edges
sharing a mesh vertex with Z_e > tau_z. Three cluster statistics are computed:
    - `excess_sum`:             sum_{e in C} (Z_e - tau_z)
    - `length_weighted_excess`: sum_{e in C} ell_e * (Z_e - tau_z)
    - `cluster_size`:           |C|

For every surrogate b, compute M_max(b) = max_{C in clusters(b)} M(C) (0 if no cluster exceeds tau_z).
Then every observed cluster C gets an exact finite-sample family-wise error-adjusted p-value:

    p_FWER(C) = (1 + sum_{b=1}^B 1[M_max(b) >= M(C)]) / (B + 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..geometry.triangulation import Mesh
from .multiple_testing import empirical_p_with_ci

_MAD_SCALE = 1.482602218505602


def standardize_obs_and_loo(
    J_obs: np.ndarray,
    J_null: np.ndarray,
    mode: str = "normal_scores",
    eps: float = 1e-6,
    seed: int = 0,
    plotting_pos: str = "hazen",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered observed edge statistics Z_obs and surrogate matrix Z_null.

    Modes:
      - `normal_scores` (default): Pooled rank-based inverse-normal scores across all
        `M = B + 1` values `(J_obs, J_0, ..., J_{B-1})` per edge:
          * `plotting_pos="hazen"` (default, midpoint): `(rank - 0.5) / (B + 1)`
          * `plotting_pos="blom"`: `(rank - 0.375) / (B + 1.25)`
        Uniform random tie-breaking preserves tie-handling symmetry conditional on
        exchangeable surrogates; when null nuisance parameters are estimated from the
        observed field Y, the overall test is an *approximate parametric-bootstrap*
        calibration rather than exact finite-sample randomization inference.
      - `log_mad`: LOO median/MAD on log(J + eps).
      - `mad`: Legacy LOO median/MAD on raw J >= 0 (exhibits positive skew bias under null).
    """
    jo = np.asarray(J_obs, dtype=np.float64)
    jn = np.asarray(J_null, dtype=np.float64)
    B, ne = jn.shape
    assert B >= 5, "Need B >= 5 surrogates for standardization"

    if mode == "normal_scores":
        M = B + 1
        all_j = np.vstack([jo[None, :], jn])  # (B + 1, E)
        rng = np.random.default_rng(seed)
        tie_keys = rng.random(all_j.shape)
        order = np.lexsort((tie_keys, all_j), axis=0)
        ranks = np.empty_like(order, dtype=np.float64)
        rows = np.arange(M, dtype=np.float64)[:, None]
        np.put_along_axis(ranks, order, rows + 1.0, axis=0)
        if plotting_pos == "hazen":
            pp = (ranks - 0.5) / M
        elif plotting_pos == "blom":
            pp = (ranks - 0.375) / (M + 0.25)
        else:
            raise ValueError(f"Unknown plotting_pos: {plotting_pos!r} (expected 'hazen' or 'blom')")
        z_all = norm.ppf(np.clip(pp, 1e-6, 1.0 - 1e-6))
        return z_all[0], z_all[1:]
    if mode == "log_mad":
        lo = np.log(np.maximum(jo, 0.0) + eps)
        ln = np.log(np.maximum(jn, 0.0) + eps)
        med = np.median(ln, axis=0)
        mad = np.median(np.abs(ln - med[None, :]), axis=0)
        z_obs = (lo - med) / (_MAD_SCALE * mad + eps)
        z_loo = np.empty_like(ln)
        idx_all = np.arange(B)
        for b in range(B):
            others = ln[idx_all != b]
            mb = np.median(others, axis=0)
            mdb = np.median(np.abs(others - mb[None, :]), axis=0)
            z_loo[b] = (ln[b] - mb) / (_MAD_SCALE * mdb + eps)
        return z_obs, z_loo
    if mode == "mad":
        med = np.median(jn, axis=0)
        mad = np.median(np.abs(jn - med[None, :]), axis=0)
        z_obs = (jo - med) / (_MAD_SCALE * mad + eps)
        z_loo = np.empty_like(jn)
        idx_all = np.arange(B)
        for b in range(B):
            others = jn[idx_all != b]
            mb = np.median(others, axis=0)
            mdb = np.median(np.abs(others - mb[None, :]), axis=0)
            z_loo[b] = (jn[b] - mb) / (_MAD_SCALE * mdb + eps)
        return z_obs, z_loo
    raise ValueError(f"Unknown standardize mode: {mode}")


def _build_edge_adjacency(mesh: Mesh) -> list[list[int]]:
    """Vertex-sharing adjacency list over interior edges (indexed 0..n_interior-1)."""
    ie = mesh.interior
    vert_to_edges: dict[int, list[int]] = {}
    for local_i, global_e in enumerate(ie):
        u, v = int(mesh.edges[global_e, 0]), int(mesh.edges[global_e, 1])
        vert_to_edges.setdefault(u, []).append(local_i)
        vert_to_edges.setdefault(v, []).append(local_i)
    adj: list[set[int]] = [set() for _ in range(len(ie))]
    for lst in vert_to_edges.values():
        if len(lst) <= 1:
            continue
        for a in lst:
            for b in lst:
                if a != b:
                    adj[a].add(b)
    return [sorted(s) for s in adj]


def _extract_supra_clusters(
    z_vec: np.ndarray,
    adj: list[list[int]],
    ell: np.ndarray,
    tau_z: float,
    min_edges: int = 2,
) -> list[dict]:
    """Extract connected components of interior edges with Z_e > tau_z."""
    active = z_vec > tau_z
    n = len(z_vec)
    visited = np.zeros(n, dtype=bool)
    clusters: list[dict] = []
    for start in np.where(active)[0]:
        if visited[start]:
            continue
        stack = [int(start)]
        visited[start] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if active[nb] and not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        if len(comp) < min_edges:
            continue
        idx = np.asarray(comp, dtype=np.int64)
        excess = z_vec[idx] - tau_z
        clusters.append({
            "edge_indices": idx,
            "cluster_size": int(len(idx)),
            "total_length": float(np.sum(ell[idx])),
            "excess_sum": float(np.sum(excess)),
            "length_weighted_excess": float(np.sum(ell[idx] * excess)),
            "max_z": float(np.max(z_vec[idx])),
            "mean_z": float(np.mean(z_vec[idx])),
        })
    clusters.sort(key=lambda d: d["excess_sum"], reverse=True)
    return clusters


def compute_loo_z_matrix(J_null: np.ndarray, eps: float = 1e-6, mode: str = "mad") -> np.ndarray:
    """Compute leave-one-out standardized Z_{b,e}^{LOO} matrix across (B, n_edges) null matrix."""
    _, z_loo = standardize_obs_and_loo(np.median(J_null, axis=0), J_null, mode=mode, eps=eps)
    return z_loo


def run_cluster_permutation_inference(
    mesh: Mesh,
    J_obs: np.ndarray,
    J_null: np.ndarray,
    tau_z: float = 2.0,
    stat_type: str = "excess_sum",
    min_edges: int = 2,
    eps: float = 1e-6,
    adj: list[list[int]] | None = None,
    Z_loo: np.ndarray | None = None,
    Z_obs: np.ndarray | None = None,
    standardize: str = "normal_scores",
    plotting_pos: str = "hazen",
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Run cluster-level maximum-statistic permutation FWER inference.

    Returns
    -------
    cluster_df : DataFrame (one row per observed supra-threshold cluster, with FWER p + 95% MC CI).
    edge_cluster_id : (n_edges,) int64 array (-1 for edges outside clusters).
    null_max_stats : (B,) float64 array of max cluster statistics across surrogates.
    """
    assert stat_type in {"excess_sum", "length_weighted_excess", "cluster_size"}
    J_obs = np.asarray(J_obs, dtype=np.float64)
    J_null = np.asarray(J_null, dtype=np.float64)
    B, ne = J_null.shape
    if adj is None:
        adj = _build_edge_adjacency(mesh)
    ell = mesh.lengths[mesh.interior]

    if Z_obs is None or Z_loo is None:
        z_o, z_l = standardize_obs_and_loo(J_obs, J_null, mode=standardize, eps=eps, plotting_pos=plotting_pos)
        if Z_obs is None:
            Z_obs = z_o
        if Z_loo is None:
            Z_loo = z_l

    # Observed clusters
    obs_clusters = _extract_supra_clusters(Z_obs, adj, ell, tau_z=tau_z, min_edges=min_edges)

    # Surrogate max cluster statistic distribution
    null_max = np.zeros(B, dtype=np.float64)
    for b in range(B):
        cl_b = _extract_supra_clusters(Z_loo[b], adj, ell, tau_z=tau_z, min_edges=min_edges)
        if cl_b:
            null_max[b] = max(c[stat_type] for c in cl_b)

    edge_cid = np.full(ne, -1, dtype=np.int64)
    if not obs_clusters:
        empty = pd.DataFrame(columns=[
            "cluster_id", "n_edges", "total_length", "excess_sum", "length_weighted_excess",
            "max_z", "mean_z", "tau_z", "stat_type", "stat_obs", "p_fwer_cluster",
            "p_fwer_ci_lo", "p_fwer_ci_hi", "null_max_median", "null_max_q95", "edge_indices",
        ])
        return empty, edge_cid, null_max

    obs_stats = np.array([c[stat_type] for c in obs_clusters], dtype=np.float64)
    exceed = np.sum(null_max[:, None] >= obs_stats[None, :], axis=0)
    p_fwer, ci_lo, ci_hi = empirical_p_with_ci(exceed, B, alpha=0.05)

    rows = []
    for cid, cl in enumerate(obs_clusters):
        edge_cid[cl["edge_indices"]] = cid
        rows.append({
            "cluster_id": int(cid),
            "n_edges": cl["cluster_size"],
            "total_length": cl["total_length"],
            "excess_sum": cl["excess_sum"],
            "length_weighted_excess": cl["length_weighted_excess"],
            "max_z": cl["max_z"],
            "mean_z": cl["mean_z"],
            "tau_z": float(tau_z),
            "stat_type": stat_type,
            "stat_obs": float(obs_stats[cid]),
            "p_fwer_cluster": float(p_fwer[cid]),
            "p_fwer_ci_lo": float(ci_lo[cid]),
            "p_fwer_ci_hi": float(ci_hi[cid]),
            "null_max_median": float(np.median(null_max)),
            "null_max_q95": float(np.quantile(null_max, 0.95)),
            "edge_indices": ",".join(str(int(e)) for e in cl["edge_indices"]),
        })
    return pd.DataFrame(rows), edge_cid, null_max


def compute_global_cluster_p(
    mesh: Mesh,
    J_obs: np.ndarray,
    J_null: np.ndarray,
    tau_z: float = 2.0,
    stat_type: str = "excess_sum",
    min_edges: int = 2,
    eps: float = 1e-6,
    adj: list[list[int]] | None = None,
    Z_loo: np.ndarray | None = None,
) -> float:
    """Return slide-level minimum cluster FWER p-value (1.0 if no supra-threshold cluster)."""
    cdf, _, _ = run_cluster_permutation_inference(
        mesh, J_obs, J_null, tau_z=tau_z, stat_type=stat_type,
        min_edges=min_edges, eps=eps, adj=adj, Z_loo=Z_loo,
    )
    if len(cdf) == 0:
        return 1.0
    return float(cdf["p_fwer_cluster"].min())

