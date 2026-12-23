#!/usr/bin/env python3
"""HiBSO V8 Per-Sample & Batch Case Runner with Automated HTML/Markdown Reports.

Supports:
  - Generic CSV/TSV pair: ``--coords coords.csv --expr expr.csv``
  - 10x Visium H5 + positions: ``--visium-h5 filtered_feature_bc_matrix.h5 --positions tissue_positions_list.csv``
  - AnnData file: ``--h5ad sample.h5ad`` (reads ``obsm['spatial']`` and ``X`` or ``layers``)
  - Batch manifest: ``--manifest cases_manifest.csv`` (processes all listed samples + ``cohort_summary.csv``)

Optional inputs:
  - ``--annotations annotations.csv`` (spot/cell labels for boundary agreement & Rao T_LM check)
  - ``--cavities-json cavities.json`` (GeoJSON polygons or list of hole coordinate rings)
  - ``--external-scores edges.csv`` or ``--external-labels labels.csv`` (runs ``HiBSO-Calibrate`` wrapper)

Outputs per sample in ``<out_dir>/<sample_id>/``:
  - ``report_<sample_id>.html``  (self-contained HTML report with embedded PNG figure)
  - ``report_<sample_id>.md``    (concise Markdown summary)
  - ``metrics_<sample_id>.json`` (complete machine-readable metrics + provenance)
  - ``edges_<sample_id>.csv``    (per-edge coordinates, J0, Z_GCIE, TFCE-FWER, BH/BY/e-BH, cavity flag)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union
from sklearn.decomposition import PCA

from hibso.calibrate import HiBSOCalibrate
from hibso.calibrate.hibso_calibrate import _cavity_rim_mask
from hibso.evaluation.boundary_metrics import (
    compute_boundary_agreement,
    extract_label_boundary_points,
)
from hibso.explainability import compute_rao_lm_test
from hibso.gcie import (
    compute_v8_gof_axes,
    run_mesh_tfce_and_ebh,
    standardize_obs_and_loo,
)
from hibso.geometry.mesh_refinement import mesh_with_target_triangles
from hibso.geometry.polygon import Domain, apply_to_domain, normalizing_transform
from hibso.models import HiBSOL1Config, fit_hibso_admm_batch
from hibso.null_models import (
    fit_aniso_gp_null,
    fit_nonstationary_fem_spde_null,
    generate_aniso_gp_surrogate,
    generate_nonstationary_fem_spde_surrogate,
)

# Split-conformal reference threshold calibrated on n_cal=520 draws (alpha_FA=0.05)
CONFORMAL_TAU_FA = 2.151


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_table(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=sep)


def _read_10x_h5(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Read a 10x Genomics filtered_feature_bc_matrix.h5 file without scanpy."""
    import h5py

    with h5py.File(path, "r") as hf:
        grp = hf["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(grp["shape"][:])
        barcodes = [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in grp["barcodes"][:]]
        feat = grp["features"]
        genes = [g.decode("utf-8") if isinstance(g, bytes) else str(g) for g in feat["name"][:]]
    mat = sp.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()
    return barcodes, genes, mat


def _load_visium_h5(
    h5_path: Path,
    pos_path: Path,
    n_svg: int = 200,
    n_pcs: int = 8,
    max_pts: int = 4500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    barcodes, _, mat = _read_10x_h5(h5_path)
    pos = pd.read_csv(pos_path, header=None)
    if pos.shape[1] >= 6:
        # Handle optional header row in Space Ranger >= 2.0
        if not str(pos.iloc[0, 1]).lstrip("-").isdigit():
            pos = pd.read_csv(pos_path)
            pos = pos.iloc[:, :6]
        pos.columns = ["barcode", "in_tissue", "row", "col", "pxl_row", "pxl_col"]
    else:
        raise ValueError(f"Expected >= 6 columns in positions file: {pos_path}")
    pos["in_tissue"] = pd.to_numeric(pos["in_tissue"], errors="coerce").fillna(0).astype(int)
    pos = pos[pos["in_tissue"] == 1].copy()
    bc_to_idx = {b: i for i, b in enumerate(barcodes)}
    keep_bc = [b for b in pos["barcode"].astype(str) if b in bc_to_idx]
    if not keep_bc:
        raise ValueError("Zero overlapping barcodes between H5 matrix and positions table.")
    pos_idx = pos.set_index("barcode").loc[keep_bc]
    xy = pos_idx[["pxl_col", "pxl_row"]].to_numpy(dtype=np.float64)
    row_ids = np.array([bc_to_idx[b] for b in keep_bc], dtype=np.int64)
    X_cnt = mat[row_ids]
    Y = _compress_counts_to_pcs(X_cnt, n_svg=n_svg, n_pcs=n_pcs, seed=seed)
    if len(xy) > max_pts:
        rng = np.random.default_rng(seed)
        sub = np.sort(rng.choice(len(xy), size=max_pts, replace=False))
        xy, Y = xy[sub], Y[sub]
        keep_bc = [keep_bc[i] for i in sub]
    return xy, Y, keep_bc


def _compress_counts_to_pcs(
    counts: sp.spmatrix | np.ndarray,
    n_svg: int = 200,
    n_pcs: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """Log-normalize counts, select top high-variance features, and extract standardized PCs."""
    if sp.issparse(counts):
        c = counts.astype(np.float64).tocsr()
        totals = np.asarray(c.sum(axis=1)).ravel()
        totals = np.where(totals > 0.0, totals, 1.0)
        scale = 1e4 / totals
        c = c.multiply(scale[:, None]).tocsr()
        c.data = np.log1p(c.data)
        mu = np.asarray(c.mean(axis=0)).ravel()
        mu2 = np.asarray(c.power(2).mean(axis=0)).ravel()
        var = np.maximum(mu2 - mu * mu, 0.0)
        k_feat = min(n_svg, c.shape[1])
        top = np.argsort(var)[-k_feat:]
        dense = c[:, top].toarray()
    else:
        arr = np.asarray(counts, dtype=np.float64)
        if np.nanmin(arr) >= 0.0 and np.nanmax(arr) > 20.0:
            totals = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
            arr = np.log1p(arr / totals * 1e4)
        if arr.shape[1] <= max(n_pcs, 12):
            sd = np.maximum(np.std(arr, axis=0, keepdims=True), 1e-8)
            return (arr - np.mean(arr, axis=0, keepdims=True)) / sd
        var = np.nanvar(arr, axis=0)
        k_feat = min(n_svg, arr.shape[1])
        top = np.argsort(var)[-k_feat:]
        dense = arr[:, top]
    if not np.all(np.isfinite(dense)):
        raise ValueError("Non-finite values detected in expression matrix before PCA; impute or filter upstream.")
    k_pc = min(n_pcs, dense.shape[1], max(dense.shape[0] - 1, 1))
    pca = PCA(n_components=k_pc, random_state=seed)
    pcs = pca.fit_transform(dense)
    sd = np.maximum(np.std(pcs, axis=0, keepdims=True), 1e-8)
    return (pcs - np.mean(pcs, axis=0, keepdims=True)) / sd


def _load_coords_expr(
    coords_path: Path,
    expr_path: Path,
    n_svg: int = 200,
    n_pcs: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cdf = _read_table(coords_path)
    edf = _read_table(expr_path)
    # Identify barcode/ID column if present
    id_col_c = next((c for c in ["barcode", "cell_id", "id", "spot_id", "Unnamed: 0"] if c in cdf.columns), None)
    id_col_e = next((c for c in ["barcode", "cell_id", "id", "spot_id", "Unnamed: 0"] if c in edf.columns), None)
    if id_col_c and id_col_e:
        cdf = cdf.set_index(id_col_c)
        edf = edf.set_index(id_col_e)
        common = [i for i in cdf.index if i in edf.index]
        if not common:
            raise ValueError("Zero overlapping IDs between coords and expr tables.")
        cdf, edf = cdf.loc[common], edf.loc[common]
        ids = [str(i) for i in common]
    else:
        if len(cdf) != len(edf):
            raise ValueError(f"Row mismatch: coords={len(cdf)}, expr={len(edf)}")
        ids = [str(i) for i in range(len(cdf))]

    x_col = next((c for c in ["x", "X", "pxl_col", "x_centroid", "coord_x"] if c in cdf.columns), cdf.columns[0])
    y_col = next((c for c in ["y", "Y", "pxl_row", "y_centroid", "coord_y"] if c in cdf.columns), cdf.columns[1])
    xy = cdf[[x_col, y_col]].to_numpy(dtype=np.float64)
    num_e = edf.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
    if num_e.shape[1] == 0:
        raise ValueError(f"No numeric columns found in expression table: {expr_path}")
    Y = _compress_counts_to_pcs(num_e, n_svg=n_svg, n_pcs=n_pcs, seed=seed)
    return xy, Y, ids


def _load_h5ad(
    h5ad_path: Path,
    n_svg: int = 200,
    n_pcs: int = 8,
    max_pts: int = 4500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray | None]:
    import anndata as ad

    adata = ad.read_h5ad(h5ad_path)
    if "spatial" not in adata.obsm:
        raise ValueError(f"Missing obsm['spatial'] in {h5ad_path}")
    xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
    ids = [str(i) for i in adata.obs_names]
    Y = _compress_counts_to_pcs(adata.X, n_svg=n_svg, n_pcs=n_pcs, seed=seed)
    labels = None
    for cand in ["region", "annotation", "layer", "domain", "pathologist_label"]:
        if cand in adata.obs.columns:
            labels = adata.obs[cand].astype(str).to_numpy()
            break
    if len(xy) > max_pts:
        rng = np.random.default_rng(seed)
        sub = np.sort(rng.choice(len(xy), size=max_pts, replace=False))
        xy, Y = xy[sub], Y[sub]
        ids = [ids[i] for i in sub]
        if labels is not None:
            labels = labels[sub]
    return xy, Y, ids, labels


def _load_annotations(ann_path: Path, ids: list[str]) -> np.ndarray:
    adf = _read_table(ann_path)
    id_col = next((c for c in ["barcode", "cell_id", "id", "ID", "Row.names", "spot_id", "Unnamed: 0"] if c in adf.columns), None)
    lbl_col = next(
        (c for c in ["label", "annot_type", "region", "annotation", "layer", "domain", "cluster", "ground_truth"] if c in adf.columns),
        adf.columns[-1],
    )
    if id_col:
        mapping = dict(zip(adf[id_col].astype(str), adf[lbl_col].astype(str)))
        return np.array([mapping.get(i, "unknown") for i in ids], dtype=object)
    if len(adf) != len(ids):
        raise ValueError(f"Annotation row count ({len(adf)}) != sample count ({len(ids)}).")
    return adf[lbl_col].astype(str).to_numpy(dtype=object)


def _domain_from_xy(xy: np.ndarray, dilate_factor: float = 1.5, cavities_json: Path | None = None) -> Domain:
    """Build a polygonal domain preserving internal cavities via union of spot disks."""
    d_nn, _ = cKDTree(xy).query(xy, k=min(2, len(xy)))
    nn_dist = float(np.median(d_nn[:, -1])) if d_nn.shape[1] > 1 else 1.0
    rad = float(dilate_factor) * max(nn_dist, 1e-6)
    geom = unary_union(MultiPoint(xy).buffer(rad))
    polys = [geom] if isinstance(geom, Polygon) else [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]
    polys = [p.simplify(0.05 * rad, preserve_topology=True) for p in polys if p.area > 0.0]
    if cavities_json is not None and cavities_json.exists():
        raw = json.loads(cavities_json.read_text(encoding="utf-8"))
        holes = []
        if isinstance(raw, list):
            for ring in raw:
                if len(ring) >= 3:
                    holes.append(Polygon(ring))
        elif isinstance(raw, dict) and raw.get("type") == "FeatureCollection":
            for feat in raw.get("features", []):
                coords = feat.get("geometry", {}).get("coordinates", [])
                if coords:
                    holes.append(Polygon(coords[0]))
        if holes:
            cut = unary_union(polys).difference(unary_union(holes))
            polys = [cut] if isinstance(cut, Polygon) else [g for g in getattr(cut, "geoms", []) if isinstance(g, Polygon)]
    return Domain(polys)


def _trust_badge(axes: dict[str, float], tau_fa: float = CONFORMAL_TAU_FA) -> tuple[str, str]:
    """Classify conformal trust badge (PASS / CAUTION / ABSTAIN) from V8 GoF axes."""
    score = max(float(axes.get("t_dir_pos", 0.0)), float(axes.get("t_rot", 0.0)), float(axes.get("t_tail", 0.0)))
    if score >= tau_fa:
        reason = max(
            [("directional_variogram", axes.get("t_dir_pos", 0.0)),
             ("rotating_anisotropy", axes.get("t_rot", 0.0)),
             ("heavy_upper_tail", axes.get("t_tail", 0.0))],
            key=lambda kv: kv[1],
        )[0]
        return "ABSTAIN", f"Conformal score {score:.2f} >= {tau_fa:.2f} (dominant axis: {reason})"
    if score >= 0.70 * tau_fa:
        return "CAUTION", f"Conformal score {score:.2f} near threshold {tau_fa:.2f}"
    return "PASS", f"Conformal score {score:.2f} < {0.70 * tau_fa:.2f} (in-domain calibration)"


def _render_figure_b64(
    sample_id: str,
    X: np.ndarray,
    Y: np.ndarray,
    mesh,
    zo: np.ndarray,
    fwer_mask: np.ndarray,
    cav_mask: np.ndarray,
    axes: dict[str, float],
    badge: str,
    labels: np.ndarray | None = None,
) -> str:
    """Render a 3-panel PNG summary figure and return it as a base64 string."""
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=130)
    # Panel 1: PC1 or annotations
    if labels is not None:
        uniq = sorted(set(str(v) for v in labels if str(v).lower() not in {"unknown", "undetermined", "nan"}))
        cmap = plt.get_cmap("tab10")
        lmap = {u: i for i, u in enumerate(uniq)}
        cols = np.array([lmap.get(str(v), -1) for v in labels])
        axs[0].scatter(X[:, 0], X[:, 1], c=cols, s=7, cmap=cmap, alpha=0.85, linewidths=0)
        axs[0].set_title(f"{sample_id}: Annotations ({len(uniq)} classes)", fontsize=10, fontweight="bold")
    else:
        axs[0].scatter(X[:, 0], X[:, 1], c=Y[:, 0], s=7, cmap="coolwarm", alpha=0.85, linewidths=0)
        axs[0].set_title(f"{sample_id}: Expression PC1 (N={len(X)})", fontsize=10, fontweight="bold")
    axs[0].set_aspect("equal")
    axs[0].set_xticks([])
    axs[0].set_yticks([])

    # Panel 2: Z_GCIE + TFCE-FWER + cavity rim
    mids = mesh.midpoints[mesh.interior]
    sc = axs[1].scatter(mids[:, 0], mids[:, 1], c=np.clip(zo, -3.0, 3.5), s=5, cmap="viridis", alpha=0.7, linewidths=0)
    if np.any(cav_mask):
        axs[1].scatter(mids[cav_mask, 0], mids[cav_mask, 1], s=10, facecolors="none", edgecolors="cyan", linewidths=0.5, label="Cavity rim")
    if np.any(fwer_mask):
        axs[1].scatter(mids[fwer_mask, 0], mids[fwer_mask, 1], s=16, c="red", marker="x", linewidths=0.9, label="TFCE-FWER")
    axs[1].legend(loc="best", fontsize=7, frameon=True)
    axs[1].set_title(f"Z_GCIE & TFCE-FWER ({int(fwer_mask.sum())} edges)", fontsize=10, fontweight="bold")
    axs[1].set_aspect("equal")
    axs[1].set_xticks([])
    axs[1].set_yticks([])
    fig.colorbar(sc, ax=axs[1], fraction=0.046, pad=0.03)

    # Panel 3: Conformal GoF axes
    names = ["T_dir+", "T_rot", "T_tail"]
    vals = [float(axes.get("t_dir_pos", 0.0)), float(axes.get("t_rot", 0.0)), float(axes.get("t_tail", 0.0))]
    colors = ["#2b8cbe" if v < 0.7 * CONFORMAL_TAU_FA else ("#fdae61" if v < CONFORMAL_TAU_FA else "#d7191c") for v in vals]
    axs[2].barh(names, vals, color=colors, height=0.55)
    axs[2].axvline(CONFORMAL_TAU_FA, color="#d7191c", linestyle="--", linewidth=1.2, label=f"tau_FA={CONFORMAL_TAU_FA:.2f}")
    axs[2].axvline(0.7 * CONFORMAL_TAU_FA, color="#fdae61", linestyle=":", linewidth=1.1, label="Caution")
    axs[2].set_xlim(0.0, max(CONFORMAL_TAU_FA * 1.35, max(vals, default=0.0) * 1.15, 0.5))
    axs[2].set_title(f"Conformal Trust Badge: {badge}", fontsize=10, fontweight="bold")
    axs[2].legend(loc="lower right", fontsize=7)
    axs[2].spines["top"].set_visible(False)
    axs[2].spines["right"].set_visible(False)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _write_reports(out_dir: Path, sample_id: str, metrics: dict, edge_df: pd.DataFrame, fig_b64: str) -> dict[str, str]:
    sdir = out_dir / sample_id
    sdir.mkdir(parents=True, exist_ok=True)
    json_path = sdir / f"metrics_{sample_id}.json"
    edge_path = sdir / f"edges_{sample_id}.csv"
    md_path = sdir / f"report_{sample_id}.md"
    html_path = sdir / f"report_{sample_id}.html"

    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    edge_df.to_csv(edge_path, index=False)

    badge = metrics["trust_badge"]
    badge_color = {"PASS": "#1b7837", "CAUTION": "#e08214", "ABSTAIN": "#b2182b"}.get(badge, "#444")

    ag_lines = ""
    if metrics.get("boundary_agreement"):
        ag = metrics["boundary_agreement"]
        ag_lines = (
            f"\n## Boundary Agreement (vs. Provided Annotations)\n\n"
            f"| Metric | TFCE-FWER | Z_GCIE top-8% |\n|---|---:|---:|\n"
            f"| F1@1.0l | {ag['tfce_fwer']['f1_1p0ell']:.4f} | {ag['z_top8']['f1_1p0ell']:.4f} |\n"
            f"| HD95 (l) | {ag['tfce_fwer']['hd95_ell'] if ag['tfce_fwer']['hd95_ell'] is not None else 'N/A'} | "
            f"{ag['z_top8']['hd95_ell'] if ag['z_top8']['hd95_ell'] is not None else 'N/A'} |\n"
            f"| Hom. FAR | {ag['tfce_fwer']['hom_interior_far']:.4f} | {ag['z_top8']['hom_interior_far']:.4f} |\n"
            f"| Cav. FAR | {ag['tfce_fwer']['cavity_rim_far'] if ag['tfce_fwer']['cavity_rim_far'] is not None else 'N/A'} | "
            f"{ag['z_top8']['cavity_rim_far'] if ag['z_top8']['cavity_rim_far'] is not None else 'N/A'} |\n"
        )

    rao_lines = ""
    if metrics.get("rao_lm"):
        r = metrics["rao_lm"]
        rao_lines = (
            f"\n## Base-Hessian Rao Score T_LM(R)\n\n"
            f"- Region tested: `{r['region']}` ({r['constraint_rank']} rank)\n"
            f"- Observed `T_LM`: `{r['t_lm_obs']:.5f}` (surrogate p = `{r['p_lm_vs_surr']:.4f}`)\n"
            f"- `Delta-SURE`: `{r['delta_sure_obs']:.3f}`\n"
        )

    md = (
        f"# HiBSO V8 Spatial Interface Report — `{sample_id}`\n\n"
        f"- **Trust Badge:** **{badge}** — {metrics['trust_reason']}\n"
        f"- **Mode:** `{metrics['mode']}` | **Null:** `{metrics['null_used']}` | **Surrogates (`B`):** `{metrics['B']}`\n"
        f"- **Geometry:** `{metrics['n_in_domain']}` / `{metrics['n_input']}` spots/cells in domain, "
        f"`{metrics['n_interior_edges']}` interior edges, `{metrics['n_cavity_rim_edges']}` cavity-rim edges, "
        f"`{metrics['n_holes']}` cavities\n"
        f"- **Global TFCE-FWER p:** `{metrics['global_fwer_p']:.4f}`\n"
        f"- **Flagged Edges:** TFCE-FWER = `{metrics['n_tfce_fwer']}`, Cluster BH = `{metrics['n_cluster_bh']}`, "
        f"Cluster BY = `{metrics['n_cluster_by']}`, Continuous e-BH = `{metrics['n_cont_ebh']}`\n"
        f"- **Conformal GoF Axes:** `T_dir+ = {metrics['gof_axes']['t_dir_pos']:.3f}`, "
        f"`T_rot = {metrics['gof_axes']['t_rot']:.3f}`, `T_tail = {metrics['gof_axes']['t_tail']:.3f}`\n"
        f"- **Wall Time:** `{metrics['wall_s']:.2f} s` | **Seed:** `{metrics['seed']}`\n"
        f"{ag_lines}{rao_lines}"
    )
    md_path.write_text(md, encoding="utf-8")

    esc_id = html.escape(sample_id)
    esc_reason = html.escape(metrics["trust_reason"])
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>HiBSO V8 Report — {esc_id}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 1120px; margin: 28px auto; padding: 0 20px; color: #222; line-height: 1.5; }}
  h1 {{ font-size: 1.55em; border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; }}
  .badge {{ display: inline-block; padding: 4px 12px; border-radius: 999px; color: #fff; font-weight: 700; font-size: 0.9em; background: {badge_color}; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 0.92em; }}
  th, td {{ border: 1px solid #d1d5db; padding: 7px 10px; text-align: left; }}
  th {{ background: #f3f4f6; }}
  img {{ max-width: 100%; height: auto; border: 1px solid #e5e7eb; border-radius: 6px; margin-top: 12px; }}
</style>
</head>
<body>
<h1>HiBSO V8 Spatial Interface Report — {esc_id}</h1>
<p><span class="badge">{badge}</span> &nbsp; {esc_reason}</p>
<table>
  <tr><th>Field</th><th>Value</th><th>Field</th><th>Value</th></tr>
  <tr><td>Mode</td><td>{html.escape(metrics['mode'])}</td><td>Null model</td><td>{html.escape(metrics['null_used'])}</td></tr>
  <tr><td>Spots / cells in domain</td><td>{metrics['n_in_domain']} / {metrics['n_input']}</td><td>Interior edges / holes</td><td>{metrics['n_interior_edges']} / {metrics['n_holes']}</td></tr>
  <tr><td>Cavity-rim edges</td><td>{metrics['n_cavity_rim_edges']}</td><td>Global TFCE-FWER p</td><td>{metrics['global_fwer_p']:.4f}</td></tr>
  <tr><td>TFCE-FWER edges</td><td>{metrics['n_tfce_fwer']}</td><td>Cluster BH / BY / e-BH</td><td>{metrics['n_cluster_bh']} / {metrics['n_cluster_by']} / {metrics['n_cont_ebh']}</td></tr>
  <tr><td>GoF axes (T_dir+, T_rot, T_tail)</td><td>{metrics['gof_axes']['t_dir_pos']:.3f}, {metrics['gof_axes']['t_rot']:.3f}, {metrics['gof_axes']['t_tail']:.3f}</td><td>Runtime / Seed</td><td>{metrics['wall_s']:.2f} s / {metrics['seed']}</td></tr>
</table>
<img src="data:image/png;base64,{fig_b64}" alt="HiBSO V8 summary panel for {esc_id}">
<p style="font-size:0.84em;color:#555;margin-top:16px;">Generated by <code>scripts/hibso_run_case.py</code>. Machine-readable outputs: <code>metrics_{esc_id}.json</code> and <code>edges_{esc_id}.csv</code>.</p>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return {"html": str(html_path), "md": str(md_path), "json": str(json_path), "edges": str(edge_path)}


def _compute_ann_masks(mesh, X: np.ndarray, labels: np.ndarray, ell: float):
    valid = np.array([str(v).lower() not in {"unknown", "undetermined", "nan", ""} for v in labels])
    if int(valid.sum()) < 20 or len(set(labels[valid])) < 2:
        return None, None, None
    gt = extract_label_boundary_points(X[valid], labels[valid], k_nn=6)
    if len(gt) < 3:
        return None, None, None
    mids = mesh.midpoints[mesh.interior]
    d_gt, _ = cKDTree(gt).query(mids)
    hom = d_gt >= (2.5 * ell)
    cav = _cavity_rim_mask(mesh, band_ell=1.5)
    return gt, hom, cav


def run_single_case(
    sample_id: str,
    out_dir: Path,
    coords: Path | None = None,
    expr: Path | None = None,
    visium_h5: Path | None = None,
    positions: Path | None = None,
    h5ad: Path | None = None,
    annotations: Path | None = None,
    cavities_json: Path | None = None,
    external_labels: Path | None = None,
    external_scores: Path | None = None,
    B: int = 199,
    alpha: float = 0.05,
    fdr_q: float = 0.05,
    n_pcs: int = 8,
    n_svg: int = 200,
    dilate_factor: float = 1.5,
    target_triangles: int | None = None,
    null_model: str = "v8_unified",
    rot_spde_thr: float = 1.5,
    seed: int = 42,
    max_pts: int = 4500,
) -> dict:
    t0 = time.perf_counter()
    input_hashes: dict[str, str] = {}
    labels: np.ndarray | None = None

    if visium_h5 and positions:
        xy, Y, ids = _load_visium_h5(visium_h5, positions, n_svg=n_svg, n_pcs=n_pcs, max_pts=max_pts, seed=seed)
        input_hashes[visium_h5.name] = _sha256_file(visium_h5)
        input_hashes[positions.name] = _sha256_file(positions)
    elif h5ad:
        xy, Y, ids, labels = _load_h5ad(h5ad, n_svg=n_svg, n_pcs=n_pcs, max_pts=max_pts, seed=seed)
        input_hashes[h5ad.name] = _sha256_file(h5ad)
    elif coords and expr:
        xy, Y, ids = _load_coords_expr(coords, expr, n_svg=n_svg, n_pcs=n_pcs, seed=seed)
        input_hashes[coords.name] = _sha256_file(coords)
        input_hashes[expr.name] = _sha256_file(expr)
    else:
        raise ValueError("Provide (--coords and --expr), (--visium-h5 and --positions), or --h5ad.")

    if annotations is not None:
        labels = _load_annotations(annotations, ids)
        input_hashes[annotations.name] = _sha256_file(annotations)

    # Normalize coordinates and build cavity-respecting triangulation
    dom_raw = _domain_from_xy(xy, dilate_factor=dilate_factor, cavities_json=cavities_json)
    tr = normalizing_transform(dom_raw)
    dom = apply_to_domain(dom_raw, tr)
    Xn = tr.forward(xy)
    if target_triangles is None:
        t_tri = int(np.clip(len(Xn) * 1.15, 250, 2600))
    else:
        t_tri = int(target_triangles)
    mesh = mesh_with_target_triangles(dom, n_target=t_tri)
    in_dom = dom.contains(Xn)
    X_in, Y_in, ids_in = Xn[in_dom], Y[in_dom], [ids[i] for i, ok in enumerate(in_dom) if ok]
    labels_in = labels[in_dom] if labels is not None else None

    mids = mesh.midpoints[mesh.interior]
    ell = float(np.median(mesh.lengths[mesh.interior]))
    cav_mask = _cavity_rim_mask(mesh, band_ell=1.5)

    # Fit null + run either HiBSO-Calibrate wrapper or standalone V8 Cached-ADMM
    if external_labels is not None or external_scores is not None:
        mode = "hibso_calibrate"
        cal = HiBSOCalibrate(null_model=null_model, B=B, alpha=alpha, fdr_q=fdr_q, rot_spde_thr=rot_spde_thr, seed=seed)
        if external_labels is not None:
            ext_lbl = _load_annotations(external_labels, ids_in)
            input_hashes[external_labels.name] = _sha256_file(external_labels)
            res = cal.calibrate(mesh, X_in, Y_in, labels=ext_lbl, gate_mode="evidence_filter", ev_z_thr=0.5, exclude_cavity_rim=True)
        else:
            sdf = _read_table(external_scores)
            s_col = next((c for c in ["score", "raw_score", "jump", "gradient"] if c in sdf.columns), sdf.columns[-1])
            s_vec = sdf[s_col].to_numpy(dtype=np.float64)
            if len(s_vec) != len(mids):
                raise ValueError(f"external_scores length ({len(s_vec)}) != interior edges ({len(mids)}).")
            input_hashes[external_scores.name] = _sha256_file(external_scores)
            flags = s_vec >= np.quantile(s_vec, 0.92)
            res = cal.calibrate(mesh, X_in, Y_in, raw_edge_scores=s_vec, raw_edge_flags=flags, gate_mode="evidence_filter", ev_z_thr=0.5, exclude_cavity_rim=True)
        j0 = res.raw_edge_scores
        zo = res.z_gcie
        fwer_mask = res.fwer_mask
        bh_mask = res.bh_mask
        by_mask = res.by_mask
        cont_ebh_mask = res.cont_ebh_mask
        global_p = float(res.global_fwer_p)
        null_used = res.null_used
        gof_axes = {k: float(v) for k, v in res.gof_axes.items()}
        rao_info = None
    else:
        mode = "hibso_v8_standalone"
        cfg = HiBSOL1Config(degree=1, lam_grad=3e-3, lam_bend=0.0, alpha0=0.06, alpha1=0.0, noise_scale=True, max_iter=15)
        ns = fit_aniso_gp_null(X_in, Y_in, seed=seed, v8_robust=True)
        gof_axes_raw = compute_v8_gof_axes(X_in, Y_in, ns, n_probes=8, seed=seed + 17, active_student_t=True)
        gof_axes = {k: float(v) for k, v in gof_axes_raw.items()}
        use_spde = (null_model == "fem_spde_alpha4") or (null_model == "v8_unified" and gof_axes["t_rot"] >= rot_spde_thr)
        if use_spde:
            spde = fit_nonstationary_fem_spde_null(mesh, X_in, Y_in, seed=seed, comp_aware=True)
            Ys = np.array([generate_nonstationary_fem_spde_surrogate(spde, seed=seed + 1000 + b) for b in range(B)])
            null_used = "nonstationary_fem_spde_alpha4"
        else:
            Ys = np.array([generate_aniso_gp_surrogate(ns, X_in, seed=seed + 1000 + b) for b in range(B)])
            null_used = "aniso_gp_v8_robust"

        fo, jn, _, Cs, _ = fit_hibso_admm_batch(mesh, X_in, Y_in, Ys, cfg, admm_iters=20, return_surr_C=True)
        zo, zn = standardize_obs_and_loo(fo.J0, jn, mode="normal_scores", seed=seed, plotting_pos="hazen")
        tfce = run_mesh_tfce_and_ebh(
            mesh, fo.J0, jn, fwer_alpha=alpha, ebh_q=fdr_q, cl_z_thr=1.65,
            max_clusters=15, e_mode="continuous_ebh", seed=seed, Z_obs=zo, Z_null=zn,
        )
        j0 = fo.J0
        fwer_mask = tfce["fwer_mask"]
        bh_mask = tfce["bh_mask"]
        by_mask = tfce["by_mask"]
        cont_ebh_mask = tfce["continuous_ebh_mask"]
        global_p = float(tfce["global_fwer_p"])

        rao_info = None
        cand_edges = np.where(fwer_mask)[0][:35]
        region_name = "tfce_fwer_cluster"
        if len(cand_edges) < 4 and labels_in is not None:
            gt_tmp, _, _ = _compute_ann_masks(mesh, X_in, labels_in, ell)
            if gt_tmp is not None:
                d_gt, _ = cKDTree(gt_tmp).query(mids)
                cand_edges = np.where(d_gt <= ell)[0][:35]
                region_name = "annotation_boundary_ribbon"
        if len(cand_edges) >= 4:
            rr = compute_rao_lm_test(fo, cand_edges, C_surrogates=Cs)
            rao_info = {
                "region": region_name,
                "constraint_rank": int(rr.constraint_rank),
                "t_lm_obs": float(rr.t_lm_obs),
                "p_lm_vs_surr": float(rr.p_lm_vs_surr),
                "delta_sure_obs": float(rr.delta_sure_obs),
            }

    badge, reason = _trust_badge(gof_axes)
    ag_info = None
    if labels_in is not None:
        gt, hom, cav = _compute_ann_masks(mesh, X_in, labels_in, ell)
        if gt is not None:
            z8_mask = zo >= np.quantile(zo, 0.92)
            a_fw = compute_boundary_agreement(mids, ell, fwer_mask, gt, hom, cav)
            a_z8 = compute_boundary_agreement(mids, ell, z8_mask, gt, hom, cav)
            def _clean(d: dict) -> dict:
                return {k: (None if (isinstance(v, float) and np.isnan(v)) else float(v)) for k, v in d.items()}
            ag_info = {"tfce_fwer": _clean(a_fw), "z_top8": _clean(a_z8)}

    edge_df = pd.DataFrame({
        "edge_idx": np.arange(len(mids), dtype=np.int64),
        "mid_x": mids[:, 0],
        "mid_y": mids[:, 1],
        "length_norm": mesh.lengths[mesh.interior],
        "J0": j0,
        "Z_GCIE": zo,
        "cavity_rim": cav_mask.astype(int),
        "tfce_fwer": fwer_mask.astype(int),
        "cluster_bh": bh_mask.astype(int),
        "cluster_by": by_mask.astype(int),
        "cont_ebh": cont_ebh_mask.astype(int),
    })

    wall_s = float(time.perf_counter() - t0)
    metrics = {
        "sample_id": sample_id,
        "mode": mode,
        "null_used": null_used,
        "B": int(B),
        "alpha": float(alpha),
        "fdr_q": float(fdr_q),
        "seed": int(seed),
        "n_input": int(len(xy)),
        "n_in_domain": int(len(X_in)),
        "n_interior_edges": int(len(mids)),
        "n_cavity_rim_edges": int(cav_mask.sum()),
        "n_holes": int(dom.n_holes),
        "ell_med": ell,
        "global_fwer_p": global_p,
        "n_tfce_fwer": int(fwer_mask.sum()),
        "n_cluster_bh": int(bh_mask.sum()),
        "n_cluster_by": int(by_mask.sum()),
        "n_cont_ebh": int(cont_ebh_mask.sum()),
        "trust_badge": badge,
        "trust_reason": reason,
        "gof_axes": gof_axes,
        "boundary_agreement": ag_info,
        "rao_lm": rao_info,
        "input_sha256": input_hashes,
        "wall_s": wall_s,
    }

    fig_b64 = _render_figure_b64(sample_id, X_in, Y_in, mesh, zo, fwer_mask, cav_mask, gof_axes, badge, labels=labels_in)
    paths = _write_reports(out_dir, sample_id, metrics, edge_df, fig_b64)
    metrics["report_paths"] = paths
    return metrics


def _opt_path(row: pd.Series, col: str, base: Path) -> Path | None:
    if col not in row or pd.isna(row[col]) or str(row[col]).strip() == "":
        return None
    p = Path(str(row[col]).strip())
    return p if p.is_absolute() else (base / p)


def main() -> int:
    ap = argparse.ArgumentParser(description="HiBSO V8 single-case and batch spatial interface runner.")
    ap.add_argument("--manifest", type=Path, help="Batch CSV manifest with per-sample paths.")
    ap.add_argument("--sample-id", type=str, default="sample")
    ap.add_argument("--coords", type=Path)
    ap.add_argument("--expr", type=Path)
    ap.add_argument("--visium-h5", type=Path)
    ap.add_argument("--positions", type=Path)
    ap.add_argument("--h5ad", type=Path)
    ap.add_argument("--annotations", type=Path)
    ap.add_argument("--cavities-json", type=Path)
    ap.add_argument("--external-labels", type=Path)
    ap.add_argument("--external-scores", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("reports"))
    ap.add_argument("--B", type=int, default=199)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--fdr-q", type=float, default=0.05)
    ap.add_argument("--n-pcs", type=int, default=8)
    ap.add_argument("--n-svg", type=int, default=200)
    ap.add_argument("--dilate-factor", type=float, default=1.5)
    ap.add_argument("--target-triangles", type=int, default=None)
    ap.add_argument("--null-model", type=str, default="v8_unified", choices=["v8_unified", "aniso_gp_v8", "fem_spde_alpha4"])
    ap.add_argument("--rot-spde-thr", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-pts", type=int, default=4500)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    if args.manifest is not None:
        mdf = pd.read_csv(args.manifest)
        base = args.manifest.parent
        for _, row in mdf.iterrows():
            sid = str(row["sample_id"])
            m = run_single_case(
                sample_id=sid,
                out_dir=args.out_dir,
                coords=_opt_path(row, "coords", base),
                expr=_opt_path(row, "expr", base),
                visium_h5=_opt_path(row, "visium_h5", base),
                positions=_opt_path(row, "positions", base),
                h5ad=_opt_path(row, "h5ad", base),
                annotations=_opt_path(row, "annotations", base),
                cavities_json=_opt_path(row, "cavities_json", base),
                external_labels=_opt_path(row, "external_labels", base),
                external_scores=_opt_path(row, "external_scores", base),
                B=int(row["B"]) if "B" in row and pd.notna(row["B"]) else args.B,
                alpha=args.alpha,
                fdr_q=args.fdr_q,
                n_pcs=args.n_pcs,
                n_svg=args.n_svg,
                dilate_factor=args.dilate_factor,
                target_triangles=args.target_triangles,
                null_model=args.null_model,
                rot_spde_thr=args.rot_spde_thr,
                seed=int(row["seed"]) if "seed" in row and pd.notna(row["seed"]) else args.seed,
                max_pts=args.max_pts,
            )
            summaries.append(m)
            print(f"[{sid}] badge={m['trust_badge']} null={m['null_used']} p_fwer={m['global_fwer_p']:.4f} n_fwer={m['n_tfce_fwer']} wall={m['wall_s']:.2f}s")
    else:
        m = run_single_case(
            sample_id=args.sample_id,
            out_dir=args.out_dir,
            coords=args.coords,
            expr=args.expr,
            visium_h5=args.visium_h5,
            positions=args.positions,
            h5ad=args.h5ad,
            annotations=args.annotations,
            cavities_json=args.cavities_json,
            external_labels=args.external_labels,
            external_scores=args.external_scores,
            B=args.B,
            alpha=args.alpha,
            fdr_q=args.fdr_q,
            n_pcs=args.n_pcs,
            n_svg=args.n_svg,
            dilate_factor=args.dilate_factor,
            target_triangles=args.target_triangles,
            null_model=args.null_model,
            rot_spde_thr=args.rot_spde_thr,
            seed=args.seed,
            max_pts=args.max_pts,
        )
        summaries.append(m)
        print(f"[{args.sample_id}] badge={m['trust_badge']} null={m['null_used']} p_fwer={m['global_fwer_p']:.4f} n_fwer={m['n_tfce_fwer']} wall={m['wall_s']:.2f}s")

    flat_rows = []
    for s in summaries:
        ag = s.get("boundary_agreement") or {}
        fw = ag.get("tfce_fwer") or {}
        z8 = ag.get("z_top8") or {}
        rao = s.get("rao_lm") or {}
        flat_rows.append({
            "sample_id": s["sample_id"],
            "mode": s["mode"],
            "null_used": s["null_used"],
            "B": s["B"],
            "n_in_domain": s["n_in_domain"],
            "n_interior_edges": s["n_interior_edges"],
            "n_cavity_rim_edges": s["n_cavity_rim_edges"],
            "n_holes": s["n_holes"],
            "trust_badge": s["trust_badge"],
            "t_dir_pos": s["gof_axes"]["t_dir_pos"],
            "t_rot": s["gof_axes"]["t_rot"],
            "t_tail": s["gof_axes"]["t_tail"],
            "global_fwer_p": s["global_fwer_p"],
            "n_tfce_fwer": s["n_tfce_fwer"],
            "n_cluster_bh": s["n_cluster_bh"],
            "n_cont_ebh": s["n_cont_ebh"],
            "fwer_f1_1p0ell": fw.get("f1_1p0ell"),
            "fwer_hom_far": fw.get("hom_interior_far"),
            "fwer_cav_far": fw.get("cavity_rim_far"),
            "z8_f1_1p0ell": z8.get("f1_1p0ell"),
            "t_lm_obs": rao.get("t_lm_obs"),
            "p_lm_vs_surr": rao.get("p_lm_vs_surr"),
            "wall_s": s["wall_s"],
        })
    pd.DataFrame(flat_rows).to_csv(args.out_dir / "cohort_summary.csv", index=False)
    print(f"Wrote cohort summary to {args.out_dir / 'cohort_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
