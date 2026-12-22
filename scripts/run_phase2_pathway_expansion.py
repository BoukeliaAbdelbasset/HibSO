#!/usr/bin/env python3
"""Phase 2 Step 4: Expand Transcriptomic Representation Beyond 4 Pathways.

Strictly leakage-free ablation comparing:
  - `pathways_4`   (DEFAULT_MODEL_PATHWAYS, k=4)
  - `svg50_pca8`   (top-50 training Moran's I SVGs -> orthogonal PCA k=8)
  - `svg50_pca16`  (top-50 training Moran's I SVGs -> orthogonal PCA k=16)
  - `svg200_pca8`  (top-min(200, G) training SVGs -> orthogonal PCA k=8)
  - `svg200_pca16` (top-min(200, G) training SVGs -> orthogonal PCA k=16)
  - `svg200_nmf8`  (top-min(200, G) training SVGs -> NMF k=8)

On verified public cohorts ONLY (NEVER pooling INT1--24):
  - Public_Verified_Visium_Cancer (n=22)
  - HEST_Xenium_Cancer (n=11)
  - GSE300147_HNSCC (n=10, 1 representative section per patient)

Evaluates:
  - Held-out spatial-block standardized RMSE
  - Exact-KKT regional counterfactual necessity (Delta_R vs matched random controls,
    using Phase 1 `aniso_gp_rff` null, B=99)
  - Tessera v0.1.13 boundary concordance on GSE300147 (n=10) & HEST Xenium (n=11)
  - Donor-level paired differences vs `pathways_4`, Wilcoxon p, and 5,000-resample
    donor-bootstrap 95% CIs.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from shapely.geometry import Polygon
from sklearn.decomposition import NMF, PCA

MODEL_PW = ("epithelial_tumor", "ecm_collagen", "fibroblast_activation", "myeloid_macrophage")

from hibso.biomarkers.biological_signatures import CANONICAL_PATHWAYS
from hibso.data.preprocessing import XENIUM_MODEL_PATHWAYS, load_processed_sample
from hibso.evaluation.spatial import blocked_holdout
from hibso.explainability import generate_matched_control_regions
from hibso.explainability.hard_constraint_solver import fit_constrained_hibso_l1
from hibso.gcie import compute_gcie_full
from hibso.geometry.mesh_refinement import mesh_with_target_triangles
from hibso.geometry.polygon import Domain, apply_to_domain, domain_from_geojson, domain_from_mask, normalizing_transform
from hibso.geometry.tissue_mask import mask_from_points
from hibso.interface_inference import extract_edge_geometry_features, extract_interface_regions
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from hibso.null_models.moran_spectral import build_spatial_weights
from hibso.splines.evaluation import point_matrix

ROOT = Path(__file__).resolve().parents[1]
HEST_DIR = ROOT / "data/raw/hest"
OUT_DIR = ROOT / "results/submission/baselines"
OUT_DIR.mkdir(parents=True, exist_ok=True)
R_TESSERA = ROOT / "scripts/run_v5_1_tessera_gse300147.R"


def _load_full_expr_slide(row_dict: dict) -> dict | None:
    ds = str(row_dict["dataset"])
    sid = str(row_dict["sample_id"])
    if ds == "GSE300147":
        p = ROOT / f"data/processed/GSE300147/{sid}.npz"
        if not p.exists():
            return None
        data, mesh = load_processed_sample(p)
        m_pw = list(XENIUM_MODEL_PATHWAYS.keys())
        pwn = list(data["pw_names"])
        mi = [pwn.index(k) for k in m_pw]
        X = np.asarray(data["xy_norm"], dtype=np.float64)
        Y_pw = np.asarray(data["pw_log"][:, mi], dtype=np.float64)
        E_log = np.asarray(data["log_expr_sub"], dtype=np.float64)
        # Keep top 500 most variable genes if huge (already 399 for GSE300147)
        return dict(X=X, Y_pw=Y_pw, E_log=E_log, mesh=mesh)

    tech = str(row_dict["tech"])
    p_ad = HEST_DIR / f"st/{sid}.h5ad"
    if not p_ad.exists():
        return None
    adata = ad.read_h5ad(p_ad)
    xy = np.asarray(adata.obsm["spatial"], float)
    Xr = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    Xr = np.asarray(Xr, np.float32)
    cnt = np.nansum(np.maximum(Xr, 0), axis=1)
    ok = np.isfinite(xy).all(1) & (cnt > 0)
    xy, Xr, cnt = xy[ok], Xr[ok], cnt[ok]
    is_int = bool(np.allclose(Xr[: min(200, len(Xr))], np.round(Xr[: min(200, len(Xr))])) and Xr.max() > 20)
    if is_int:
        X_log = np.log1p(np.maximum(Xr, 0) * ((1e4 if tech.startswith("Visium") else 100.0) / np.maximum(cnt[:, None], 1.0)))
    else:
        X_log = np.maximum(Xr, 0.0)
    gmap = {str(g).upper(): i for i, g in enumerate(adata.var_names)}
    cols = []
    for pn in MODEL_PW:
        gi = [gmap[g.upper()] for g in CANONICAL_PATHWAYS[pn] if g.upper() in gmap]
        if len(gi) >= 2:
            cols.append(X_log[:, gi].mean(1))
    if len(cols) < 2 or len(xy) < 200:
        return None
    Y_pw = np.column_stack(cols).astype(np.float64)

    p_geo = HEST_DIR / f"tissue_seg/{sid}_contours.geojson"
    dom_raw = None
    if p_geo.exists():
        try:
            dr = domain_from_geojson(p_geo)
            tot_a = sum(p.area for p in dr.polygons)
            tol = np.sqrt(tot_a) * 0.008
            polys = []
            for p in dr.polygons:
                if p.area < 0.01 * tot_a:
                    continue
                holes = [h for h in p.interiors if Polygon(h).area >= 0.001 * tot_a]
                ps = Polygon(p.exterior, holes).simplify(tol, preserve_topology=True)
                if ps.is_valid and ps.area > 0:
                    polys.append(ps)
            if polys:
                dom_raw = Domain(polys)
        except Exception:
            dom_raw = None
    if dom_raw is None:
        m_fb, x0, y0, st = mask_from_points(xy, grid=128)
        dom_raw = domain_from_mask(m_fb, origin=(x0, y0), spacing=(st, st))

    tf = normalizing_transform(dom_raw, 1.0)
    dom = apply_to_domain(dom_raw, tf)
    xy_n = tf.forward(xy)
    ins = np.where(dom.contains(xy_n))[0]
    if len(ins) > 6000:
        ins = np.sort(np.random.default_rng(0).choice(ins, 6000, replace=False))
    mesh = mesh_with_target_triangles(dom, n_target=550 if tech.startswith("Visium") else 650, min_angle=25.0, tol=0.2)

    # Pre-filter to top 1,200 non-zero variance genes for fast vectorized Moran's I
    E_sub = X_log[ins]
    gv = np.var(E_sub, axis=0)
    if E_sub.shape[1] > 1200:
        top_v = np.argsort(gv)[::-1][:1200]
        E_sub = E_sub[:, top_v]
    else:
        E_sub = E_sub[:, gv > 1e-8]
    return dict(X=xy_n[ins], Y_pw=Y_pw[ins], E_log=E_sub.astype(np.float64), mesh=mesh)


def _rank_svgs_moran_train(X_tr: np.ndarray, E_tr: np.ndarray, k_top: int) -> np.ndarray:
    """Vectorized global Moran's I across all genes strictly on training spots (zero leakage!)."""
    N, G = E_tr.shape
    W = build_spatial_weights(X_tr, k=min(10, max(2, N - 1)))
    s0 = float(W.sum())
    Z = E_tr - E_tr.mean(axis=0, keepdims=True)
    den = np.sum(Z * Z, axis=0)
    WZ = W @ Z
    num = np.sum(Z * WZ, axis=0)
    mi = np.where(den > 1e-12, (N / max(s0, 1e-12)) * (num / np.maximum(den, 1e-12)), -1.0)
    k = min(k_top, G)
    return np.argsort(mi)[::-1][:k]


def build_representations_train_only(
    X_tr: np.ndarray, E_all: np.ndarray, Y_pw_all: np.ndarray, tr: np.ndarray
) -> dict[str, np.ndarray]:
    """Fit SVG ranking, PCA, NMF, and channel standardization STRICTLY on training indices `tr`."""
    reps: dict[str, np.ndarray] = {}
    mu_p = Y_pw_all[tr].mean(axis=0, keepdims=True)
    sd_p = np.maximum(Y_pw_all[tr].std(axis=0, keepdims=True), 1e-6)
    reps["pathways_4"] = (Y_pw_all - mu_p) / sd_p

    E_tr = E_all[tr]
    E_nn = np.maximum(E_all, 0.0)
    svg200 = _rank_svgs_moran_train(X_tr, E_tr, min(200, E_all.shape[1]))
    svg50 = svg200[: min(50, len(svg200))]

    for tag, idx_g, ks in [("svg50", svg50, (8, 16)), ("svg200", svg200, (8, 16))]:
        mu_g = E_tr[:, idx_g].mean(axis=0, keepdims=True)
        sd_g = np.maximum(E_tr[:, idx_g].std(axis=0, keepdims=True), 1e-6)
        Es_tr = (E_tr[:, idx_g] - mu_g) / sd_g
        Es_all = (E_all[:, idx_g] - mu_g) / sd_g
        k_max = min(max(ks), Es_tr.shape[0] - 2, Es_tr.shape[1])
        pca = PCA(n_components=k_max, random_state=0).fit(Es_tr)
        Z_all = pca.transform(Es_all)
        for k in ks:
            if k <= Z_all.shape[1]:
                zk = Z_all[:, :k]
                reps[f"{tag}_pca{k}"] = (zk - zk[tr].mean(0, keepdims=True)) / np.maximum(zk[tr].std(0, keepdims=True), 1e-6)

    # NMF k=8 on non-negative top-200 SVGs fit strictly on training spots
    k_nmf = min(8, E_nn[tr][:, svg200].shape[0] - 2, len(svg200))
    if k_nmf >= 2:
        nmf = NMF(n_components=k_nmf, init="nndsvda", max_iter=250, random_state=0)
        W_tr = nmf.fit_transform(E_nn[tr][:, svg200] + 1e-6)
        W_all = nmf.transform(E_nn[:, svg200] + 1e-6)
        reps["svg200_nmf8"] = (W_all - W_tr.mean(0, keepdims=True)) / np.maximum(W_tr.std(0, keepdims=True), 1e-6)
    return reps


def _boot_ci_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ms = d[idx].mean(axis=1)
    return float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))


def _worker(row_dict: dict) -> list[dict]:
    sid = str(row_dict["sample_id"])
    cohort = str(row_dict["cohort"])
    ds = str(row_dict["dataset"])
    duid = str(row_dict["donor_uid"])
    loaded = _load_full_expr_slide(row_dict)
    if loaded is None:
        return []
    X, Y_pw, E_log, mesh = loaded["X"], loaded["Y_pw"], loaded["E_log"], loaded["mesh"]
    if len(X) < 120 or E_log.shape[1] < 20:
        return []
    tr, te, _ = blocked_holdout(X, holdout_frac=0.25, n_blocks=20, seed=0, buffer=0.025)
    if len(tr) < 60 or len(te) < 30:
        return []

    reps = build_representations_train_only(X[tr], E_log, Y_pw, tr)
    geom_df = extract_edge_geometry_features(mesh, X[tr])
    ie = mesh.interior
    mids = mesh.midpoints[ie]
    ell_med = float(np.median(mesh.lengths[ie]))

    # Run Tessera once per Xenium/GSE slide on svg200_pca8 (richer representation) for concordance
    tess_bdy = None
    if cohort in {"HEST_Xenium_Cancer", "GSE300147_HNSCC"} and "svg200_pca8" in reps:
        Y_t = reps["svg200_pca8"]
        with tempfile.TemporaryDirectory() as td:
            ic = Path(td) / f"{sid}_in.csv"
            oc = Path(td) / f"{sid}_out.csv"
            cols = {f"c{j+1}": Y_t[:, j] for j in range(Y_t.shape[1])}
            pd.DataFrame({"x": X[:, 0], "y": X[:, 1], **cols}).to_csv(ic, index=False)
            p = subprocess.run(["Rscript", str(R_TESSERA), str(ic), str(oc), "15", "80"], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
            if p.returncode == 0 and oc.exists():
                to = pd.read_csv(oc)
                xt = to[["x", "y"]].to_numpy(dtype=np.float64)
                tids = np.unique(to["tile_id"].astype(str).to_numpy(), return_inverse=True)[1]
                tree_t = cKDTree(xt)
                _, idxt = tree_t.query(xt, k=4)
                bps = [0.5 * (xt[tids != tids[idxt[:, nb]]] + xt[idxt[tids != tids[idxt[:, nb]], nb]]) for nb in range(1, 4) if np.any(tids != tids[idxt[:, nb]])]
                if bps:
                    tess_bdy = np.vstack(bps)

    out_rows = []
    cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, lam_bend=0.0, alpha0=0.06, alpha1=0.0, noise_scale=True, max_iter=20)
    B_te, ic_te = point_matrix(mesh, X[te], cfg.degree, snap=True)
    for rname, Y_std in reps.items():
        t0 = time.perf_counter()
        fit = HiBSOL1Model(mesh, cfg).fit(X[tr], Y_std[tr])
        pred, ins = fit.predict(X[te], snap=True)
        ok = ins & np.all(np.isfinite(pred), axis=1)
        rmse = float(np.sqrt(np.mean((Y_std[te][ok] - pred[ok]) ** 2))) if ok.sum() >= 10 else float("nan")

        gcie = compute_gcie_full(
            mesh, cfg, X[tr], Y_std[tr], fit,
            null_family="aniso_gp_rff", detrend_mode="linear",
            n_surrogates=199, tau_z=2.0, compute_null_persistence=False,
            freeze_alpha=True, standardize="normal_scores", seed=0,
        )
        z_scores = gcie["edge_df"]["Z_gcie"].to_numpy(dtype=np.float64)
        cdf = gcie["cluster_df"]
        n_sig_cl = int((cdf["p_fwer_cluster"] <= 0.05).sum()) if len(cdf) else 0

        # Exact-KKT regional counterfactual necessity Delta_R (matching run_unified_real_cohorts.py identically)
        regs = extract_interface_regions(mesh, z_scores, top_frac=0.08, min_edges=3, max_regions=3)
        ctrls, _ = generate_matched_control_regions(mesh, geom_df, regs, z_scores, n_controls_per_region=2, seed=0)

        def _delta_r(reg_list) -> float:
            vals = []
            if ok.sum() < 10:
                return float("nan")
            base_mse = float(np.mean((Y_std[te][ok] - pred[ok]) ** 2))
            for rg in reg_list:
                sol = fit_constrained_hibso_l1(fit, rg.edge_indices, mode="irls", max_iter=20, tol=1e-6, schur_solver="schur_iter_refine")
                pc = np.where(ic_te[:, None], B_te @ sol.C, np.nan)
                okc = ok & ic_te & np.all(np.isfinite(pc), axis=1)
                if okc.sum() >= 10:
                    vals.append(float(np.mean((Y_std[te][okc] - pc[okc]) ** 2)) - base_mse)
            return float(np.mean(vals)) if vals else float("nan")

        cand_dr = _delta_r(regs)
        ctrl_dr = _delta_r(ctrls)
        net_dr = float(cand_dr - ctrl_dr) if (np.isfinite(cand_dr) and np.isfinite(ctrl_dr)) else float("nan")

        # Tessera concordance (top-8% GCIE edges)
        med_dist_ell, hit_1ell = float("nan"), float("nan")
        if tess_bdy is not None:
            k_top = max(1, int(0.08 * len(z_scores)))
            t_idx = np.argsort(z_scores)[::-1][:k_top]
            d_b = cKDTree(tess_bdy).query(mids[t_idx], k=1)[0]
            med_dist_ell = float(np.median(d_b) / max(ell_med, 1e-12))
            hit_1ell = float(np.mean(d_b <= ell_med))

        out_rows.append({
            "cohort": cohort,
            "dataset": ds,
            "donor_uid": duid,
            "sample_id": sid,
            "representation": rname,
            "n_channels": int(Y_std.shape[1]),
            "rmse": rmse,
            "n_sig_clusters_fwer05": n_sig_cl,
            "cand_delta_R": cand_dr,
            "ctrl_delta_R": ctrl_dr,
            "net_delta_R": net_dr,
            "tess_med_dist_ell": med_dist_ell,
            "tess_hit_1ell": hit_1ell,
            "wall_s": float(time.perf_counter() - t0),
        })
    return out_rows


def main() -> None:
    t0 = time.perf_counter()
    prov = pd.read_csv(ROOT / "data/metadata/patient_provenance_v3.csv")
    pub22 = prov[(prov["dataset"] == "HEST-1k") & (prov["tech"] == "Visium") & (prov["disease_state"] == "Cancer") & prov["donor_verified"] & (~prov["is_internal"]) & (~prov["is_duplicate"])].copy()
    pub22["cohort"] = "Public_Verified_Visium_Cancer"
    xen11 = prov[(prov["dataset"] == "HEST-1k") & (prov["tech"] == "Xenium") & (prov["disease_state"] == "Cancer") & prov["donor_verified"] & (~prov["is_duplicate"])].copy()
    xen11["cohort"] = "HEST_Xenium_Cancer"
    gse10 = prov[(prov["dataset"] == "GSE300147") & (prov["disease_state"] == "Cancer")].drop_duplicates(subset=["donor_uid"], keep="first").copy()
    gse10["cohort"] = "GSE300147_HNSCC"
    slides = pd.concat([pub22, xen11, gse10], ignore_index=True)
    print(f"[PATHWAY EXP] Running 6 representations on {len(slides)} public verified slides...", flush=True)

    nw = min(14, os.cpu_count() or 8)
    with ProcessPoolExecutor(max_workers=nw) as ex:
        all_rows = [r for sub in ex.map(_worker, [r.to_dict() for _, r in slides.iterrows()]) for r in sub]
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "pathway_expansion_per_slide.csv", index=False)

    # Donor-level summary + paired comparison vs pathways_4 (5,000-resample bootstrap 95% CI)
    sum_rows = []
    for cohort, gc in df.groupby("cohort"):
        piv_dr = gc.pivot_table(index="donor_uid", columns="representation", values="net_delta_R", aggfunc="mean")
        piv_rm = gc.pivot_table(index="donor_uid", columns="representation", values="rmse", aggfunc="mean")
        piv_ht = gc.pivot_table(index="donor_uid", columns="representation", values="tess_hit_1ell", aggfunc="mean")
        for rname in sorted(gc["representation"].unique()):
            gr = gc[gc["representation"] == rname]
            dg = gr.groupby("donor_uid")[["rmse", "cand_delta_R", "ctrl_delta_R", "net_delta_R", "n_sig_clusters_fwer05", "tess_med_dist_ell", "tess_hit_1ell", "wall_s"]].mean()
            row = {
                "cohort": cohort,
                "representation": rname,
                "n_channels": int(gr["n_channels"].iloc[0]),
                "n_donors": int(len(dg)),
                "rmse_mean": float(dg["rmse"].mean()),
                "n_sig_cl_mean": float(dg["n_sig_clusters_fwer05"].mean()),
                "cand_delta_R_mean": float(dg["cand_delta_R"].mean()),
                "ctrl_delta_R_mean": float(dg["ctrl_delta_R"].mean()),
                "net_delta_R_mean": float(dg["net_delta_R"].mean()),
                "tess_med_dist_ell_mean": float(dg["tess_med_dist_ell"].mean()) if dg["tess_med_dist_ell"].notna().any() else float("nan"),
                "tess_hit_1ell_mean": float(dg["tess_hit_1ell"].mean()) if dg["tess_hit_1ell"].notna().any() else float("nan"),
                "wall_s_med": float(dg["wall_s"].median()),
                "diff_net_dr_vs_pw4": float("nan"),
                "diff_net_dr_ci_lo": float("nan"),
                "diff_net_dr_ci_hi": float("nan"),
                "wilcoxon_p_net_dr_vs_pw4": float("nan"),
                "diff_rmse_vs_pw4": float("nan"),
                "diff_rmse_ci_lo": float("nan"),
                "diff_rmse_ci_hi": float("nan"),
                "diff_hit1ell_vs_pw4": float("nan"),
                "diff_hit1ell_ci_lo": float("nan"),
                "diff_hit1ell_ci_hi": float("nan"),
            }
            if rname != "pathways_4" and "pathways_4" in piv_dr.columns and rname in piv_dr.columns:
                pair = piv_dr[["pathways_4", rname]].dropna()
                if len(pair) >= 5:
                    a, b = pair[rname].to_numpy(), pair["pathways_4"].to_numpy()
                    lo, hi = _boot_ci_diff(a, b, n_boot=5000, seed=42)
                    row["diff_net_dr_vs_pw4"] = float(np.mean(a - b))
                    row["diff_net_dr_ci_lo"] = lo
                    row["diff_net_dr_ci_hi"] = hi
                    if np.allclose(a, b):
                        row["wilcoxon_p_net_dr_vs_pw4"] = 1.0
                    else:
                        row["wilcoxon_p_net_dr_vs_pw4"] = float(wilcoxon(a, b).pvalue)
                pr = piv_rm[["pathways_4", rname]].dropna()
                if len(pr) >= 5:
                    a, b = pr[rname].to_numpy(), pr["pathways_4"].to_numpy()
                    lo, hi = _boot_ci_diff(a, b, n_boot=5000, seed=42)
                    row["diff_rmse_vs_pw4"] = float(np.mean(a - b))
                    row["diff_rmse_ci_lo"] = lo
                    row["diff_rmse_ci_hi"] = hi
                if "pathways_4" in piv_ht.columns and rname in piv_ht.columns:
                    ph = piv_ht[["pathways_4", rname]].dropna()
                    if len(ph) >= 5:
                        a, b = ph[rname].to_numpy(), ph["pathways_4"].to_numpy()
                        lo, hi = _boot_ci_diff(a, b, n_boot=5000, seed=42)
                        row["diff_hit1ell_vs_pw4"] = float(np.mean(a - b))
                        row["diff_hit1ell_ci_lo"] = lo
                        row["diff_hit1ell_ci_hi"] = hi
            sum_rows.append(row)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "pathway_expansion_summary.csv", index=False)
    print(f"[PATHWAY EXP] ALL DONE in {time.perf_counter()-t0:.1f}s -> {OUT_DIR}", flush=True)
    print(sum_df[["cohort", "representation", "n_channels", "n_donors", "rmse_mean", "n_sig_cl_mean", "net_delta_R_mean", "diff_net_dr_vs_pw4", "diff_net_dr_ci_lo", "diff_net_dr_ci_hi", "tess_hit_1ell_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()

