#!/usr/bin/env python3
"""Master Research Revision Experiment Suite for Nature Computational Science.

Executes Milestones 3-6 cleanly, deterministically, and reproducibly:
  M3: Anisotropic GP calibration diagnosis (baseline RFF vs higher RFF vs B=499 vs cluster_size/mass).
  M4: Topology-aware mesh-GP null (sparse SPD graph-Matern (kappa^2 I + L)^{-1}) vs coordinate RFF-GP:
      cross-cavity correlation, disconnected-component independence, calibration, and runtime.
  M5: Expanded synthetic topology stress (no-hole, 1-cavity, 3-cavities, narrow-bridge) &
      5-arm component ablation (raw top-8%, iso-GP, aniso-RFF-GP, P1-FEM+RFF-GP, kNN-grad+RFF-GP).
  M6: Interface perturbation stability (80% subsampling bootstrap) & complete-pipeline
      stage-by-stage wall-clock + peak RAM profiling.

All outputs saved to `results/revision/` with seeds, versions, and SHA256-ready metadata.
"""
from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import sklearn
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hibso.gcie import run_cluster_permutation_inference, standardize_obs_and_loo
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from hibso.null_models.anisotropic_gp import fit_aniso_gp_null, generate_aniso_gp_surrogate

OUT = ROOT / "results_revision"
OUT.mkdir(parents=True, exist_ok=True)


def _cp_ci(k: int, n: int) -> tuple[float, float]:
    res = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    return float(res.low), float(res.high)


def _build_domain_mesh(kind: str, max_area: float = 1.0 / 180.0):
    if kind == "square_no_hole":
        poly = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        return triangulate_domain(Domain([poly]), max_area=max_area, min_angle=25.0)
    if kind == "single_cavity":
        ext = [(0, 0), (1, 0), (1, 1), (0, 1)]
        h1 = [(0.38, 0.38), (0.62, 0.38), (0.62, 0.62), (0.38, 0.62)]
        return triangulate_domain(Domain([Polygon(ext, [h1])]), max_area=max_area, min_angle=25.0)
    if kind == "three_cavities":
        ext = [(0, 0), (1, 0), (1, 1), (0, 1)]
        h = [
            [(0.20, 0.20), (0.33, 0.20), (0.33, 0.34), (0.20, 0.34)],
            [(0.62, 0.18), (0.76, 0.18), (0.76, 0.31), (0.62, 0.31)],
            [(0.38, 0.62), (0.54, 0.62), (0.54, 0.76), (0.38, 0.76)],
        ]
        return triangulate_domain(Domain([Polygon(ext, h)]), max_area=max_area, min_angle=25.0)
    if kind == "narrow_bridge":
        # Two lobes connected by a thin central bridge (y in [0.43, 0.57])
        ext = [
            (0.0, 0.0), (0.43, 0.0), (0.43, 0.43), (0.57, 0.43), (0.57, 0.0),
            (1.0, 0.0), (1.0, 1.0), (0.57, 1.0), (0.57, 0.57), (0.43, 0.57),
            (0.43, 1.0), (0.0, 1.0),
        ]
        return triangulate_domain(Domain([Polygon(ext)]), max_area=max_area, min_angle=25.0)
    if kind == "two_disconnected":
        p1 = Polygon([(0.0, 0.0), (0.42, 0.0), (0.42, 1.0), (0.0, 1.0)])
        p2 = Polygon([(0.58, 0.0), (1.0, 0.0), (1.0, 1.0), (0.58, 1.0)])
        return triangulate_domain(Domain([p1, p2]), max_area=max_area, min_angle=25.0)
    raise ValueError(f"Unknown domain kind: {kind}")


def _sample_pts(mesh, n_target: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chunks, tot = [], 0
    while tot < n_target:
        cand = rng.uniform(0.01, 0.99, size=(max(n_target * 2, 1000), 2))
        cand = cand[mesh.domain.contains(cand)]
        chunks.append(cand)
        tot += len(cand)
    return np.vstack(chunks)[:n_target].astype(np.float64)


def _aniso_gp_field(X: np.ndarray, seed: int, G: int = 4, aspect: float = 4.0, l_base: float = 0.22, sigma: float = 0.08) -> np.ndarray:
    rng = np.random.default_rng(seed)
    th = np.deg2rad(25.0)
    u = np.cos(th) * X[:, 0] + np.sin(th) * X[:, 1]
    v = -np.sin(th) * X[:, 0] + np.cos(th) * X[:, 1]
    lx, ly = l_base * np.sqrt(aspect), l_base / np.sqrt(aspect)
    n_rff = 240
    wu = rng.normal(size=n_rff) / lx
    wv = rng.normal(size=n_rff) / ly
    ph = rng.uniform(0, 2 * np.pi, size=n_rff)
    Phi = np.sqrt(2.0 / n_rff) * np.cos(u[:, None] * wu[None, :] + v[:, None] * wv[None, :] + ph[None, :])
    Y = Phi @ rng.normal(size=(n_rff, G))
    Y = (Y - Y.mean(axis=0, keepdims=True)) / np.maximum(Y.std(axis=0, keepdims=True), 1e-12)
    Y = Y + rng.normal(0.0, sigma, size=Y.shape)
    return (Y - Y.mean(axis=0, keepdims=True)) / np.maximum(Y.std(axis=0, keepdims=True), 1e-12)


def _step_field(X: np.ndarray, delta: float, sigma: float, seed: int, G: int = 4) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    th = np.deg2rad(33.0)
    s = (X[:, 0] - 0.5) * np.cos(th) + (X[:, 1] - 0.5) * np.sin(th)
    side = (s >= 0.0).astype(np.float64)
    smooth = 0.25 * np.sin(2.0 * np.pi * X[:, 0]) * np.cos(1.5 * np.pi * X[:, 1])
    Y = np.zeros((len(X), G), dtype=np.float64)
    for g in range(G):
        sgn = 1.0 if (g % 2 == 0) else -1.0
        Y[:, g] = smooth + sgn * 0.5 * delta * (2.0 * side - 1.0) + rng.normal(0.0, sigma, len(X))
    Y = (Y - Y.mean(axis=0, keepdims=True)) / np.maximum(Y.std(axis=0, keepdims=True), 1e-12)
    return Y, s


def _mesh_matern_null_setup(mesh, X: np.ndarray, Y: np.ndarray, kappa: float = 8.0):
    """Sparse SPD mesh-aware graph-Matern null operator: (kappa^2 I + L)^{-1} on triangulation vertices.
    Strictly preserves connected components and respects cavities (zero cross-cavity shortcutting).
    """
    nv = mesh.n_verts
    edges = mesh.edges
    lengths = np.maximum(mesh.lengths, 1e-12)
    # Inverse-length weighted cotangent-like positive graph Laplacian (strictly PSD, block-diagonal over components)
    w = 1.0 / lengths
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    vals = np.concatenate([w, w])
    W = sp.coo_matrix((vals, (rows, cols)), shape=(nv, nv)).tocsr()
    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sp.diags(deg) - W
    # Normalize L by median positive degree for mesh-size invariance
    med_d = float(np.median(deg[deg > 0])) if np.any(deg > 0) else 1.0
    Ln = L / med_d
    # SPD precision matrix (strictly PD for kappa > 0)
    P = (kappa ** 2 * sp.identity(nv, format="csc") + Ln).tocsc()
    lu = spla.splu(P)

    # Barycentric-like sparse interpolation from mesh vertices to observations X
    tree_v = cKDTree(mesh.verts)
    _, nn = tree_v.query(X, k=3)
    d = np.linalg.norm(X[:, None, :] - mesh.verts[nn], axis=2) + 1e-12
    iw = 1.0 / d
    iw /= iw.sum(axis=1, keepdims=True)
    Interp = sp.coo_matrix((iw.ravel(), (np.repeat(np.arange(len(X)), 3), nn.ravel())), shape=(len(X), nv)).tocsr()

    # Empirical cross-channel covariance Cholesky factor
    cov = np.cov(Y.T)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov = cov + 1e-6 * np.eye(cov.shape[0])
    L_gene = np.linalg.cholesky(cov)
    return {"lu": lu, "Interp": Interp, "L_gene": L_gene, "nv": nv, "G": Y.shape[1], "P": P, "Ln": Ln}


def _sample_mesh_matern(state: dict, seed: int, nug_frac: float = 0.05) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nv, G = state["nv"], state["G"]
    Z = rng.normal(size=(nv, G))
    U = state["lu"].solve(Z)
    F = state["Interp"] @ U
    F = (F - F.mean(axis=0, keepdims=True)) / np.maximum(F.std(axis=0, keepdims=True), 1e-12)
    N_obs = F.shape[0]
    eps = rng.normal(size=(N_obs, G))
    Y_s = np.sqrt(1.0 - nug_frac) * F + np.sqrt(nug_frac) * eps
    return Y_s @ state["L_gene"].T


def _local_knn_jumps(X: np.ndarray, Y: np.ndarray, mesh, k: int = 12) -> np.ndarray:
    e_int = mesh.interior
    mids, nrms = mesh.midpoints[e_int], mesh.normals[e_int]
    _, idxs = cKDTree(X).query(mids, k=min(k, len(X)))
    out = np.zeros(len(e_int), dtype=np.float64)
    for i, nb in enumerate(idxs):
        d = (X[nb] - mids[i]) @ nrms[i]
        p, n = d >= 0.0, d < 0.0
        if np.any(p) and np.any(n):
            diff = np.mean(Y[nb[p]], axis=0) - np.mean(Y[nb[n]], axis=0)
            out[i] = float(np.sqrt(np.mean(diff ** 2)))
    return out


def _fem_smooth_jumps(X: np.ndarray, Y: np.ndarray, mesh, lam: float = 1e-3) -> np.ndarray:
    nv, tris, areas, gb = mesh.n_verts, mesh.tris, mesh.areas, mesh.grad_bary
    rows, cols, vals = [], [], []
    for a in range(3):
        for b in range(3):
            rows.append(tris[:, a]); cols.append(tris[:, b])
            vals.append(areas * np.sum(gb[:, a, :] * gb[:, b, :], axis=1))
    K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nv, nv)).tocsr()
    _, nn = cKDTree(mesh.verts).query(X, k=3)
    d = np.linalg.norm(X[:, None, :] - mesh.verts[nn], axis=2) + 1e-12
    w = 1.0 / d; w /= w.sum(axis=1, keepdims=True)
    B = sp.coo_matrix((w.ravel(), (np.repeat(np.arange(len(X)), 3), nn.ravel())), shape=(len(X), nv)).tocsr()
    U = spla.spsolve(((1.0 / len(X)) * (B.T @ B) + lam * K + 1e-6 * sp.identity(nv)).tocsc(), (1.0 / len(X)) * (B.T @ Y))
    if U.ndim == 1:
        U = U[:, None]
    gt = np.einsum("mka,mkc->mac", gb, U[tris])
    gn = np.sqrt(np.mean(np.sum(gt ** 2, axis=1), axis=1))
    et = mesh.edge_tris[mesh.interior]
    return 0.5 * (gn[et[:, 0]] + gn[et[:, 1]])


def _sig_mask_from_cluster(mesh, j_obs, j_null, zo, zn, stat_type="excess_sum"):
    cl_df, _, _ = run_cluster_permutation_inference(mesh, j_obs, j_null, tau_z=2.0, stat_type=stat_type, Z_obs=zo, Z_loo=zn)
    sm = np.zeros(len(mesh.interior), dtype=bool)
    for _, crow in cl_df.iterrows():
        if float(crow["p_fwer_cluster"]) <= 0.05:
            sm[[int(x) for x in str(crow["edge_indices"]).split(",") if x.strip()]] = True
    return sm


def m3_aniso_calibration() -> dict:
    print("=== [M3] Anisotropic GP Calibration Investigation ===", flush=True)
    mesh = _build_domain_mesh("three_cavities")
    cfg = HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=8e-3, alpha1=0.0, ridge=1e-6, max_iter=20)
    model = HiBSOL1Model(mesh, cfg)
    variants = [
        ("baseline_B199_rff200_mass", 199, 200, "excess_sum"),
        ("highB_B499_rff200_mass", 499, 200, "excess_sum"),
        ("highRFF_B199_rff480_mass", 199, 480, "excess_sum"),
        ("cluster_size_B199_rff200", 199, 200, "cluster_size"),
    ]
    R = 50
    rows = []
    for name, B, n_rff, stype in variants:
        fwer_hits, edge_t1 = 0, []
        t0 = time.perf_counter()
        for r in range(R):
            X = _sample_pts(mesh, 380, seed=100 + 17 * r)
            Y = _aniso_gp_field(X, seed=500 + 23 * r)
            ns = fit_aniso_gp_null(X, Y, seed=800 + r)
            fo = model.fit(X, Y)
            jn = np.zeros((B, len(mesh.interior)))
            for b in range(B):
                Ys = generate_aniso_gp_surrogate(ns, X, seed=2000 + 503 * r + b, n_rff=n_rff)
                jn[b] = model.fit(X, Ys, alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0
            zo, zn = standardize_obs_and_loo(fo.J0, jn, mode="normal_scores", seed=13 + r)
            edge_t1.append(float(np.mean(zo >= 1.6448536)))
            sm = _sig_mask_from_cluster(mesh, fo.J0, jn, zo, zn, stat_type=stype)
            fwer_hits += int(np.any(sm))
        lo, hi = _cp_ci(fwer_hits, R)
        dt = time.perf_counter() - t0
        row = {
            "variant": name, "R": R, "B": B, "n_rff": n_rff, "stat_type": stype,
            "cluster_fwer": fwer_hits / R, "cp95_lo": lo, "cp95_hi": hi,
            "edge_type1_mean": float(np.mean(edge_t1)), "wall_s": dt,
        }
        rows.append(row)
        print(f"  {name}: cFWER={row['cluster_fwer']:.3f} [{lo:.3f}, {hi:.3f}], edge_t1={row['edge_type1_mean']:.3f}, {dt:.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "aniso_calibration_audit.csv", index=False)
    return {"variants": rows}


def m4_topology_aware_mesh_gp() -> dict:
    print("=== [M4] Topology-Aware Mesh-GP Null Experiment ===", flush=True)
    # 1. Cross-cavity shortcutting & disconnected-component independence test
    mesh_disc = _build_domain_mesh("two_disconnected", max_area=1.0 / 120.0)
    X_d = _sample_pts(mesh_disc, 360, seed=11)
    Y_d = _aniso_gp_field(X_d, seed=22)
    left = X_d[:, 0] < 0.45
    right = X_d[:, 0] > 0.55

    # Coordinate RFF-GP cross-component correlation
    ns_d = fit_aniso_gp_null(X_d, Y_d, seed=33)
    corr_rff_disc = []
    for b in range(40):
        Ys = generate_aniso_gp_surrogate(ns_d, X_d, seed=100 + b)
        corr_rff_disc.append(abs(float(np.corrcoef(Ys[left, 0].mean() * 0 + Ys[left][:, 0][:min(left.sum(), right.sum())], Ys[right][:, 0][:min(left.sum(), right.sum())])[0, 1])))
    # Mesh-aware graph-Matern cross-component correlation
    ms_d = _mesh_matern_null_setup(mesh_disc, X_d, Y_d, kappa=1.5)
    # Check exact block-diagonal property: mean correlation across components over 80 draws
    ml_all, mr_all = [], []
    for b in range(80):
        Ys = _sample_mesh_matern(ms_d, seed=200 + b)
        ml_all.append(float(np.mean(Ys[left, 0])))
        mr_all.append(float(np.mean(Ys[right, 0])))
    rff_ml, rff_mr = [], []
    for b in range(80):
        Ys = generate_aniso_gp_surrogate(ns_d, X_d, seed=300 + b)
        rff_ml.append(float(np.mean(Ys[left, 0])))
        rff_mr.append(float(np.mean(Ys[right, 0])))
    r_disc_mesh = float(abs(np.corrcoef(ml_all, mr_all)[0, 1]))
    r_disc_rff = float(abs(np.corrcoef(rff_ml, rff_mr)[0, 1]))
    print(f"  Disconnected-component mean-field |r|: RFF-GP={r_disc_rff:.3f} vs Mesh-Matern={r_disc_mesh:.3f}", flush=True)

    # 2. Cross-cavity gap correlation (narrow cavity wall vs long around-cavity path)
    mesh_cav = _build_domain_mesh("single_cavity", max_area=1.0 / 160.0)
    X_c = _sample_pts(mesh_cav, 400, seed=44)
    Y_c = _aniso_gp_field(X_c, seed=55)
    # Pick two bands immediately across the cavity (left x in [0.28,0.37], right x in [0.63,0.72], y in [0.44,0.56])
    band_l = (X_c[:, 0] > 0.25) & (X_c[:, 0] < 0.37) & (X_c[:, 1] > 0.42) & (X_c[:, 1] < 0.58)
    band_r = (X_c[:, 0] > 0.63) & (X_c[:, 0] < 0.75) & (X_c[:, 1] > 0.42) & (X_c[:, 1] < 0.58)
    ns_c = fit_aniso_gp_null(X_c, Y_c, seed=66)
    ms_c = _mesh_matern_null_setup(mesh_cav, X_c, Y_c, kappa=1.5)
    c_rff_l, c_rff_r, c_m_l, c_m_r = [], [], [], []
    for b in range(80):
        yr = generate_aniso_gp_surrogate(ns_c, X_c, seed=400 + b)
        ym = _sample_mesh_matern(ms_c, seed=500 + b)
        c_rff_l.append(float(np.mean(yr[band_l, 0]))); c_rff_r.append(float(np.mean(yr[band_r, 0])))
        c_m_l.append(float(np.mean(ym[band_l, 0]))); c_m_r.append(float(np.mean(ym[band_r, 0])))
    r_cav_rff = float(np.corrcoef(c_rff_l, c_rff_r)[0, 1])
    r_cav_mesh = float(np.corrcoef(c_m_l, c_m_r)[0, 1])
    print(f"  Cross-cavity mean correlation r: RFF-GP={r_cav_rff:+.3f} vs Mesh-Matern={r_cav_mesh:+.3f}", flush=True)

    # 3. Null calibration comparison on three_cavities (R=40, B=99)
    mesh3 = _build_domain_mesh("three_cavities")
    cfg = HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=8e-3, alpha1=0.0, ridge=1e-6, max_iter=20)
    model = HiBSOL1Model(mesh3, cfg)
    R, B = 40, 99
    fw_rff, fw_mesh = 0, 0
    t_rff, t_mesh = 0.0, 0.0
    for r in range(R):
        X = _sample_pts(mesh3, 380, seed=700 + r)
        Y = _aniso_gp_field(X, seed=800 + r)
        fo = model.fit(X, Y)
        tr0 = time.perf_counter()
        ns = fit_aniso_gp_null(X, Y, seed=900 + r)
        jn_r = np.array([model.fit(X, generate_aniso_gp_surrogate(ns, X, seed=1000 + 101 * r + b), alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0 for b in range(B)])
        t_rff += time.perf_counter() - tr0
        zor, znr = standardize_obs_and_loo(fo.J0, jn_r, mode="normal_scores", seed=17 + r)
        fw_rff += int(np.any(_sig_mask_from_cluster(mesh3, fo.J0, jn_r, zor, znr)))

        tm0 = time.perf_counter()
        ms = _mesh_matern_null_setup(mesh3, X, Y, kappa=1.5)
        jn_m = np.array([model.fit(X, _sample_mesh_matern(ms, seed=2000 + 101 * r + b), alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0 for b in range(B)])
        t_mesh += time.perf_counter() - tm0
        zom, znm = standardize_obs_and_loo(fo.J0, jn_m, mode="normal_scores", seed=17 + r)
        fw_mesh += int(np.any(_sig_mask_from_cluster(mesh3, fo.J0, jn_m, zom, znm)))

    out = {
        "disconnected_abs_r": {"rff_gp": r_disc_rff, "mesh_matern": r_disc_mesh},
        "cross_cavity_r": {"rff_gp": r_cav_rff, "mesh_matern": r_cav_mesh},
        "three_cav_aniso_null_R40_B99": {
            "rff_gp_cfwer": fw_rff / R, "rff_gp_cp95": list(_cp_ci(fw_rff, R)), "rff_gp_s": t_rff,
            "mesh_matern_cfwer": fw_mesh / R, "mesh_matern_cp95": list(_cp_ci(fw_mesh, R)), "mesh_matern_s": t_mesh,
        },
    }
    print(f"  3-cavity aniso null (R={R}, B={B}): RFF-GP cFWER={fw_rff/R:.3f} ({t_rff:.1f}s) vs Mesh-Matern cFWER={fw_mesh/R:.3f} ({t_mesh:.1f}s)", flush=True)
    pd.DataFrame([out["three_cav_aniso_null_R40_B99"]]).to_csv(OUT / "topology_aware_null.csv", index=False)
    return out


def m5_topology_stress_and_ablation() -> dict:
    print("=== [M5] Topology Stress (4 domains) & 5-Arm Component Ablation ===", flush=True)
    kinds = ["square_no_hole", "single_cavity", "three_cavities", "narrow_bridge"]
    cfg = HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=8e-3, alpha1=0.0, ridge=1e-6, max_iter=20)
    R, B = 15, 49
    th = np.deg2rad(33.0)
    rows = []
    for kind in kinds:
        mesh = _build_domain_mesh(kind, max_area=1.0 / 180.0)
        model = HiBSOL1Model(mesh, cfg)
        mids = mesh.midpoints[mesh.interior]
        s_mid = (mids[:, 0] - 0.5) * np.cos(th) + (mids[:, 1] - 0.5) * np.sin(th)
        ell = float(np.median(mesh.lengths[mesh.interior]))
        true_bdy = np.abs(s_mid) <= 1.2 * ell
        acc = {m: {"hit": [], "fpr": []} for m in ("HiBSO_raw_top8", "HiBSO_isoGP", "HiBSO_anisoGP", "FEM_anisoGP", "kNN_anisoGP")}
        for r in range(R):
            X = _sample_pts(mesh, 400, seed=100 + 19 * r)
            Y, _ = _step_field(X, 0.8, 0.08, seed=300 + 29 * r)
            fo = model.fit(X, Y)
            # Raw top-8%
            sm_raw = fo.J0 >= float(np.quantile(fo.J0, 0.92))
            acc["HiBSO_raw_top8"]["hit"].append(float(np.any(sm_raw & true_bdy)))
            acc["HiBSO_raw_top8"]["fpr"].append(float(np.mean(sm_raw[~true_bdy])))
            # Aniso RFF-GP
            ns = fit_aniso_gp_null(X, Y, seed=600 + r)
            Ys_list = [generate_aniso_gp_surrogate(ns, X, seed=900 + 53 * r + b) for b in range(B)]
            jn_h = np.array([model.fit(X, ys, alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0 for ys in Ys_list])
            zo, zn = standardize_obs_and_loo(fo.J0, jn_h, mode="normal_scores", seed=11 + r)
            sm = _sig_mask_from_cluster(mesh, fo.J0, jn_h, zo, zn)
            acc["HiBSO_anisoGP"]["hit"].append(float(np.any(sm & true_bdy)))
            acc["HiBSO_anisoGP"]["fpr"].append(float(np.mean(sm[~true_bdy])))
            # Iso GP (mesh-Matern kappa=2.0)
            ms_iso = _mesh_matern_null_setup(mesh, X, Y, kappa=2.0)
            jn_i = np.array([model.fit(X, _sample_mesh_matern(ms_iso, seed=1500 + 53 * r + b), alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0 for b in range(B)])
            zoi, zni = standardize_obs_and_loo(fo.J0, jn_i, mode="normal_scores", seed=11 + r)
            smi = _sig_mask_from_cluster(mesh, fo.J0, jn_i, zoi, zni)
            acc["HiBSO_isoGP"]["hit"].append(float(np.any(smi & true_bdy)))
            acc["HiBSO_isoGP"]["fpr"].append(float(np.mean(smi[~true_bdy])))
            # FEM smooth + aniso RFF-GP
            jf = _fem_smooth_jumps(X, Y, mesh)
            jn_f = np.array([_fem_smooth_jumps(X, ys, mesh) for ys in Ys_list])
            zof, znf = standardize_obs_and_loo(jf, jn_f, mode="normal_scores", seed=11 + r)
            smf = _sig_mask_from_cluster(mesh, jf, jn_f, zof, znf)
            acc["FEM_anisoGP"]["hit"].append(float(np.any(smf & true_bdy)))
            acc["FEM_anisoGP"]["fpr"].append(float(np.mean(smf[~true_bdy])))
            # kNN-grad + aniso RFF-GP
            jk = _local_knn_jumps(X, Y, mesh)
            jn_k = np.array([_local_knn_jumps(X, ys, mesh) for ys in Ys_list])
            zok, znk = standardize_obs_and_loo(jk, jn_k, mode="normal_scores", seed=11 + r)
            smk = _sig_mask_from_cluster(mesh, jk, jn_k, zok, znk)
            acc["kNN_anisoGP"]["hit"].append(float(np.any(smk & true_bdy)))
            acc["kNN_anisoGP"]["fpr"].append(float(np.mean(smk[~true_bdy])))
        for m, v in acc.items():
            rows.append({"topology": kind, "method": m, "R": R, "B": B, "hit_rate": float(np.mean(v["hit"])), "off_bdy_fpr": float(np.mean(v["fpr"]))})
        print(f"  {kind}: " + " | ".join(f"{m}={np.mean(acc[m]['hit']):.2f}(fpr={np.mean(acc[m]['fpr']):.3f})" for m in acc), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "topology_stress_ablation.csv", index=False)
    return {"rows": rows}


def m6_stability_and_profiling() -> dict:
    print("=== [M6a] Interface Perturbation Stability (80% subsample, R=20) ===", flush=True)
    mesh = _build_domain_mesh("three_cavities", max_area=1.0 / 180.0)
    cfg = HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=8e-3, alpha1=0.0, ridge=1e-6, max_iter=20)
    model = HiBSOL1Model(mesh, cfg)
    X = _sample_pts(mesh, 450, seed=42)
    Y, _ = _step_field(X, 0.8, 0.08, seed=42)
    th = np.deg2rad(33.0)
    mids = mesh.midpoints[mesh.interior]
    s_mid = (mids[:, 0] - 0.5) * np.cos(th) + (mids[:, 1] - 0.5) * np.sin(th)
    ell = float(np.median(mesh.lengths[mesh.interior]))
    true_bdy = np.abs(s_mid) <= 1.2 * ell

    R_boot = 20
    freq = np.zeros(len(mids), dtype=np.float64)
    rng = np.random.default_rng(7)
    for b in range(R_boot):
        sub = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
        fb = model.fit(X[sub], Y[sub])
        # Top-8% edge stability map
        freq += (fb.J0 >= float(np.quantile(fb.J0, 0.92))).astype(np.float64)
    freq /= R_boot
    mean_freq_true = float(np.mean(freq[true_bdy]))
    mean_freq_off = float(np.mean(freq[~true_bdy]))
    frac_stable_true = float(np.mean(freq[true_bdy] >= 0.8))
    print(f"  Edge-selection freq (80% subsample, R={R_boot}): true_bdy={mean_freq_true:.3f} (stable>=0.8: {frac_stable_true:.2f}) vs off_bdy={mean_freq_off:.3f}", flush=True)

    print("=== [M6b] Complete-Pipeline Runtime & Peak RAM Breakdown ===", flush=True)
    prof_rows = []
    B_p = 49
    for N in (500, 1500, 3000):
        t_tri0 = time.perf_counter()
        mp = _build_domain_mesh("three_cavities", max_area=1.0 / (160.0 if N <= 500 else (260.0 if N <= 1500 else 360.0)))
        Xp = _sample_pts(mp, N, seed=10 + N)
        Yp, _ = _step_field(Xp, 0.8, 0.08, seed=20 + N)
        t_tri = time.perf_counter() - t_tri0

        mod = HiBSOL1Model(mp, cfg)
        t_fit0 = time.perf_counter()
        fo = mod.fit(Xp, Yp)
        t_fit_obs = time.perf_counter() - t_fit0

        t_nf0 = time.perf_counter()
        ns = fit_aniso_gp_null(Xp, Yp, seed=30 + N)
        t_null_fit = time.perf_counter() - t_nf0

        t_sg0 = time.perf_counter()
        Ys_l = [generate_aniso_gp_surrogate(ns, Xp, seed=100 + b) for b in range(B_p)]
        t_surr_gen = time.perf_counter() - t_sg0

        t_sp0 = time.perf_counter()
        jn = np.array([mod.fit(Xp, ys, alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0 for ys in Ys_l])
        t_spline_null = time.perf_counter() - t_sp0

        t_cl0 = time.perf_counter()
        zo, zn = standardize_obs_and_loo(fo.J0, jn, mode="normal_scores", seed=7)
        _ = _sig_mask_from_cluster(mp, fo.J0, jn, zo, zn)
        t_cluster = time.perf_counter() - t_cl0

        tot = t_tri + t_fit_obs + t_null_fit + t_surr_gen + t_spline_null + t_cluster
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        rec = {
            "N": N, "n_tris": mp.n_tris, "n_edges": len(mp.interior), "B": B_p,
            "triangulation_s": t_tri, "obs_spline_s": t_fit_obs, "null_fit_s": t_null_fit,
            "surr_gen_s": t_surr_gen, "null_splines_s": t_spline_null, "cluster_inf_s": t_cluster,
            "total_pipeline_s": tot, "peak_rss_mb": rss_mb,
        }
        prof_rows.append(rec)
        print(f"  N={N:4d} (M={mp.n_tris}, E={len(mp.interior)}, B={B_p}): total={tot:.2f}s "
              f"[tri={t_tri:.2f}, null_fit={t_null_fit:.2f}, surr_gen={t_surr_gen:.2f}, null_spl={t_spline_null:.2f}, cl={t_cluster:.2f}] peak={rss_mb:.0f}MB", flush=True)
    pd.DataFrame(prof_rows).to_csv(OUT / "pipeline_profiling.csv", index=False)
    return {
        "stability": {"R_boot": R_boot, "mean_freq_true": mean_freq_true, "mean_freq_off": mean_freq_off, "frac_stable_true_ge08": frac_stable_true},
        "profiling": prof_rows,
        "hardware": {"cpus": os.cpu_count(), "machine": platform.machine(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
    }


def main() -> int:
    t_all = time.perf_counter()
    summary = {
        "m3_aniso_calibration": m3_aniso_calibration(),
        "m4_topology_aware_mesh_gp": m4_topology_aware_mesh_gp(),
        "m5_topology_stress_and_ablation": m5_topology_stress_and_ablation(),
        "m6_stability_and_profiling": m6_stability_and_profiling(),
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    (OUT / "ncs_revision_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL MILESTONES 3-6 COMPLETE in {summary['elapsed_s']:.1f}s -> {OUT}/ncs_revision_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

