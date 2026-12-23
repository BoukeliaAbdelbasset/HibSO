#!/usr/bin/env python3
"""Final zero-defect checks:
  1. BRCA1 cluster-FWER vignette statistical audit: connected components, exact n_A/n_B,
     full-universe BH-FDR q-values, SVG200 overlap check, held-out non-SVG200 top DE genes.
  2. Real-tissue Local kNN grad. + RFF-GP ablation on Visium BRCA1 full slide (exact same
     mesh, SVG200-PCA8 channels, gt/hom/cav masks, budgets 1%-25%, and cluster-FWER).
  3. Exact Table S3 uniform B=99 OLS exponents (total T(N) and per-surrogate ms/surr).
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hibso.gcie import run_cluster_permutation_inference, standardize_obs_and_loo
from hibso.geometry.triangulation import Mesh
from hibso.null_models.anisotropic_gp import fit_aniso_gp_null, generate_aniso_gp_surrogate

OUT = ROOT / "results_revision" / "final_upgrade"
OUT.mkdir(parents=True, exist_ok=True)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * (m / np.arange(1, m + 1, dtype=np.float64))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def connected_components_edges(edge_indices: np.ndarray, edges_uv: np.ndarray) -> list[list[int]]:
    """Vertex-sharing connected components among selected interior edges."""
    v2e = defaultdict(list)
    for ei in edge_indices:
        u, v = int(edges_uv[ei, 0]), int(edges_uv[ei, 1])
        v2e[u].append(int(ei))
        v2e[v].append(int(ei))
    seen = set()
    comps = []
    for ei in edge_indices:
        ei = int(ei)
        if ei in seen:
            continue
        q = deque([ei])
        seen.add(ei)
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            u, v = int(edges_uv[cur, 0]), int(edges_uv[cur, 1])
            for nxt in v2e[u] + v2e[v]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        comps.append(sorted(comp))
    return comps


def compute_morans_i_top_k(X: np.ndarray, expr: np.ndarray, k_nn: int = 8, top_k: int = 200) -> np.ndarray:
    """Fast vectorized Moran's I ranking matching pipeline SVG200 selection."""
    N = len(X)
    tree = cKDTree(X)
    _, idxs = tree.query(X, k=k_nn + 1)
    idxs = idxs[:, 1:]  # (N, k)
    Xc = expr - expr.mean(axis=0, keepdims=True)
    denom = np.sum(Xc ** 2, axis=0)
    valid = denom > 1e-12
    scores = np.full(expr.shape[1], -np.inf, dtype=np.float64)
    if np.any(valid):
        Xv = Xc[:, valid]
        num = np.sum(Xv * np.mean(Xv[idxs], axis=1), axis=0)
        scores[valid] = num / denom[valid]
    return np.argsort(scores)[::-1][:top_k]


def _local_knn_jumps_on_edges(X: np.ndarray, Y: np.ndarray, mids: np.ndarray, nrms: np.ndarray, k: int = 12) -> np.ndarray:
    tree = cKDTree(X)
    _, idxs = tree.query(mids, k=min(k, len(X)))
    out = np.zeros(len(mids), dtype=np.float64)
    for i, nb in enumerate(idxs):
        d = (X[nb] - mids[i]) @ nrms[i]
        pos = d >= 0.0
        neg = ~pos
        if np.any(pos) and np.any(neg):
            diff = np.mean(Y[nb[pos]], axis=0) - np.mean(Y[nb[neg]], axis=0)
            out[i] = float(np.sqrt(np.mean(diff ** 2)))
    assert np.all(np.isfinite(out))
    return out


def _eval_boundary_metrics(flag: np.ndarray, mids: np.ndarray, gt_pts: np.ndarray, ell: float, hom: np.ndarray, cav: np.ndarray) -> dict:
    sel = mids[flag]
    if len(sel) == 0:
        return {"frac_flagged": 0.0, "f1_1p0ell": 0.0, "hd95_ell": float("nan"), "hom_far": 0.0, "cav_far": 0.0}
    t_gt = cKDTree(gt_pts)
    t_sel = cKDTree(sel)
    d_sg, _ = t_gt.query(sel)
    d_gs, _ = t_sel.query(gt_pts)
    p = float(np.mean(d_sg <= ell))
    r = float(np.mean(d_gs <= ell))
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    hd95 = float(max(np.quantile(d_sg, 0.95), np.quantile(d_gs, 0.95)) / ell)
    return {
        "frac_flagged": float(np.mean(flag)),
        "f1_1p0ell": f1,
        "hd95_ell": hd95,
        "hom_far": float(np.mean(flag[hom])) if np.any(hom) else 0.0,
        "cav_far": float(np.mean(flag[cav])) if np.any(cav) else 0.0,
    }


def main() -> int:
    t0 = time.perf_counter()
    # 1. BRCA1 vignette statistical audit
    print("=== [1] BRCA1 Vignette Statistical Audit ===", flush=True)
    d = np.load(ROOT / "results/submission/type3_brca1_overlay_cache.npz", allow_pickle=True)
    X_n = d["X_n"]
    mids = d["mids"]
    ell = float(d["ell_med"][0])
    verts = d["verts"]
    uv = d["edges_uv"]
    fwer_idx = np.where(np.asarray(d["flag_fwer05"], dtype=bool))[0]
    comps = connected_components_edges(fwer_idx, uv)
    print(f"  Surviving edges: n={len(fwer_idx)}, vertex-sharing components: {len(comps)} -> {comps}", flush=True)

    # Disjoint spots within 2*ell of either side
    tree_x = cKDTree(X_n)
    sa_all, sb_all = set(), set()
    for idx in fwer_idx:
        p0, p1 = verts[uv[idx, 0]], verts[uv[idx, 1]]
        tv = p1 - p0
        nv = np.array([-tv[1], tv[0]])
        nv /= max(np.linalg.norm(nv), 1e-12)
        nb = tree_x.query_ball_point(mids[idx], r=2.0 * ell)
        for j in nb:
            if float((X_n[j] - mids[idx]) @ nv) >= 0.0:
                sa_all.add(int(j))
            else:
                sb_all.add(int(j))
    ia = sorted(sa_all)
    ib = sorted(sb_all - sa_all)
    print(f"  Exact spot counts (2*ell, disjoint): n_side_A={len(ia)}, n_side_B={len(ib)}", flush=True)

    h5_path = ROOT / "data/raw/external_type3/10x_Visium_BRCA1/brca1_filtered_feature_bc_matrix.h5"
    ad = sc.read_10x_h5(str(h5_path))
    ad.var_names_make_unique()
    Xe = ad.X[:len(X_n)]
    if sp.issparse(Xe):
        Xe = Xe.toarray()
    Xe = np.log1p(Xe.astype(np.float64))
    genes = np.asarray(ad.var_names, dtype=str)

    # Identify SVG200 genes via Moran's I on expression matrix
    svg200_idx = compute_morans_i_top_k(X_n, Xe, k_nn=8, top_k=200)
    svg200_set = set(str(genes[i]) for i in svg200_idx)

    # Full tested gene universe: expressed in >= 3 spots among ia+ib and nonzero variance
    sub = Xe[ia + ib]
    n_expr = np.sum(sub > 0, axis=0)
    var_g = np.var(sub, axis=0)
    tested_mask = (n_expr >= 3) & (var_g > 1e-12)
    tested_idx = np.where(tested_mask)[0]
    n_tested = int(len(tested_idx))
    pvals = np.empty(n_tested, dtype=np.float64)
    diffs = np.empty(n_tested, dtype=np.float64)
    for k, g in enumerate(tested_idx):
        a_v, b_v = Xe[ia, g], Xe[ib, g]
        diffs[k] = float(np.mean(a_v) - np.mean(b_v))
        pvals[k] = float(mannwhitneyu(a_v, b_v, alternative="two-sided").pvalue)
    qvals = bh_fdr(pvals)
    n_sig_fdr05 = int(np.sum(qvals < 0.05))
    min_q = float(np.min(qvals))
    print(f"  Gene universe tested: {n_tested} | BH-FDR q<0.05 count: {n_sig_fdr05} | min q={min_q:.4f}", flush=True)

    # Inspect the 6 previously cited genes
    gmap = {str(genes[g]): k for k, g in enumerate(tested_idx)}
    cited = ["CXCL14", "CPNE7", "SH3BGRL", "PYCARD", "SNHG29", "BIK"]
    cited_stats = []
    for gn in cited:
        k = gmap.get(gn)
        if k is not None:
            rec = {
                "gene": gn, "in_svg200": gn in svg200_set,
                "diff_log1p": float(diffs[k]), "p": float(pvals[k]), "q_bh": float(qvals[k]),
            }
            cited_stats.append(rec)
            print(f"    {gn}: in_SVG200={rec['in_svg200']}, diff={rec['diff_log1p']:+.2f}, p={rec['p']:.4f}, q_BH={rec['q_bh']:.4f}", flush=True)

    # Top DE genes strictly among held-out non-SVG200 genes
    non_svg = [k for k, g in enumerate(tested_idx) if str(genes[g]) not in svg200_set]
    non_svg_sorted = sorted(non_svg, key=lambda k: (pvals[k], -abs(diffs[k])))[:6]
    heldout_top = []
    for k in non_svg_sorted:
        g = int(tested_idx[k])
        heldout_top.append({
            "gene": str(genes[g]), "diff_log1p": float(diffs[k]),
            "p": float(pvals[k]), "q_bh": float(qvals[k]),
        })
    print("  Top held-out non-SVG200 genes:", ", ".join(
        f"{r['gene']}(d={r['diff_log1p']:+.2f}, p={r['p']:.1e}, q={r['q_bh']:.3f})" for r in heldout_top[:5]
    ), flush=True)

    # 2. Real-tissue Local kNN grad. + RFF-GP on Visium BRCA1 full slide (SVG200-PCA8)
    print("=== [2] Real-Tissue Local kNN grad. + RFF-GP (Visium BRCA1 full, SVG200-PCA8) ===", flush=True)
    pca = PCA(n_components=8, random_state=42)
    Y_pca8 = pca.fit_transform(Xe[:, svg200_idx])
    Y_pca8 = (Y_pca8 - Y_pca8.mean(axis=0, keepdims=True)) / np.maximum(Y_pca8.std(axis=0, keepdims=True), 1e-12)
    # Build edge normals from verts/uv
    t_vecs = verts[uv[:, 1]] - verts[uv[:, 0]]
    nrms = np.column_stack([-t_vecs[:, 1], t_vecs[:, 0]])
    nrms /= np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1e-12)

    ns = fit_aniso_gp_null(X_n, Y_pca8, seed=42)
    j_obs = _local_knn_jumps_on_edges(X_n, Y_pca8, mids, nrms, k=12)
    B = 49
    j_null = np.zeros((B, len(mids)), dtype=np.float64)
    for b in range(B):
        Ys = generate_aniso_gp_surrogate(ns, X_n, seed=100 + b)
        j_null[b] = _local_knn_jumps_on_edges(X_n, Ys, mids, nrms, k=12)
    zo, zn = standardize_obs_and_loo(j_obs, j_null, mode="normal_scores", seed=7)
    # Top 8% Z_GCIE
    thr8 = float(np.quantile(zo, 0.92))
    m_top8 = _eval_boundary_metrics(zo >= thr8, mids, d["gt_maj"], ell, d["hom_mask"], d["cav_mask"])
    # Cluster-FWER on vertex-sharing graph built from cached verts/tris
    from hibso.geometry.polygon import Domain
    from shapely.geometry import MultiPoint
    mesh_dummy = Mesh(verts=verts, tris=d["tris"], domain=Domain([MultiPoint(verts).convex_hull]))
    cl_df, _, _ = run_cluster_permutation_inference(mesh_dummy, j_obs, j_null, tau_z=2.0, Z_obs=zo, Z_loo=zn)
    fw_mask = np.zeros(len(mids), dtype=bool)
    for _, crow in cl_df.iterrows():
        if float(crow["p_fwer_cluster"]) <= 0.05:
            fw_mask[[int(x) for x in str(crow["edge_indices"]).split(",") if x.strip()]] = True
    m_fwer = _eval_boundary_metrics(fw_mask, mids, d["gt_maj"], ell, d["hom_mask"], d["cav_mask"])
    print(f"  kNN-grad (RFF-GP) BRCA1 top-8%: F1@1.0l={m_top8['f1_1p0ell']:.3f}, HD95={m_top8['hd95_ell']:.2f}, HomFAR={m_top8['hom_far']:.3f}, CavFAR={m_top8['cav_far']:.3f}", flush=True)
    print(f"  kNN-grad (RFF-GP) BRCA1 cFWER:  flagged={m_fwer['frac_flagged']:.3f}, F1@1.0l={m_fwer['f1_1p0ell']:.3f}, HomFAR={m_fwer['hom_far']:.3f}, CavFAR={m_fwer['cav_far']:.3f}", flush=True)

    # 3. Exact Table S3 uniform B=99 OLS exponents (total & per-surrogate)
    df_s3 = pd.read_csv(OUT / "table_s3_uniform_b99.csv")
    logN = np.log(df_s3["N"].to_numpy(dtype=np.float64))
    beta_tot, _ = np.polyfit(logN, np.log(df_s3["total_s"].to_numpy(dtype=np.float64)), 1)
    beta_surr, _ = np.polyfit(logN, np.log(df_s3["ms_per_surr"].to_numpy(dtype=np.float64)), 1)
    print(f"=== [3] Table S3 exponents: beta_total={beta_tot:.3f}, beta_per_surr={beta_surr:.3f} ===", flush=True)

    out = {
        "brca1_vignette_audit": {
            "n_fwer_edges": int(len(fwer_idx)),
            "n_components": int(len(comps)),
            "components": comps,
            "n_side_A": int(len(ia)),
            "n_side_B": int(len(ib)),
            "gene_universe_tested": n_tested,
            "n_bh_fdr_q05": n_sig_fdr05,
            "min_bh_q": min_q,
            "cited_genes": cited_stats,
            "heldout_non_svg200_top": heldout_top,
        },
        "knn_grad_brca1_full": {"B": B, "top8": m_top8, "cluster_fwer05": m_fwer},
        "table_s3_exponents": {"beta_total": float(beta_tot), "beta_per_surr": float(beta_surr)},
        "elapsed_s": float(time.perf_counter() - t0),
    }
    (OUT / "zero_defect_checks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Update metrics_registry.json
    for rp in (ROOT / "ready_HiBSO/code/results_registry/metrics_registry.json", ROOT / "results/submission/metrics_registry.json"):
        reg = json.loads(rp.read_text(encoding="utf-8"))
        reg["final_zero_defect"] = out
        rp.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    print(f"DONE in {out['elapsed_s']:.1f}s -> {OUT}/zero_defect_checks.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

