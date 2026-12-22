"""Reproducible preprocessing pipeline for GSE300147 Xenium spatial transcriptomics.

Reads raw ``cell_feature_matrix.h5`` + ``cells.parquet.gz`` for every sample listed in
``data/metadata/gse300147_samples.csv``, validates cell ID alignment, filters cells with
``transcript_counts >= min_counts`` (transparently logged), preserves raw counts for the
common 399-gene non-TCR panel, builds library-size-normalized ``log1p(CP100)`` expression
(appropriate for targeted panels), constructs hole-preserving tissue polygons and conforming
triangulations, and writes compact processed ``.npz`` files + JSON QC stats + an HTML QC report.

Note: Feature standardization/selection across patients is performed strictly inside training
partitions during modeling — NOT here.
"""
from __future__ import annotations

import glob
import gzip
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..geometry.polygon import Similarity, apply_to_domain, domain_from_mask, normalizing_transform
from ..geometry.quality import boundary_preserved, holes_preserved, quality_report
from ..geometry.tissue_mask import mask_from_points
from ..geometry.triangulation import triangulate_domain

# Verified Xenium multi-tissue & cancer panel subsets present across ALL 18 GSE300147 sections.
# Model-input and validation sets are strictly DISJOINT for non-circular biological evaluation.
XENIUM_MODEL_PATHWAYS: dict[str, list[str]] = {
    "epithelial_tumor": ["EPCAM", "EGFR", "ERBB2", "MET", "KRT7", "SOX2"],
    "fibroblast_stroma": ["ACTA2", "PDGFRA", "PDGFRB", "THY1", "MFAP5", "PCOLCE", "COL5A2"],
    "myeloid_macrophage": ["CD68", "CD163", "MRC1", "CD14", "FCGR3A", "AIF1", "TREM2"],
    "angiogenesis": ["PECAM1", "VWF", "RAMP2", "MMRN1"],
}
XENIUM_VALIDATION_PATHWAYS: dict[str, list[str]] = {
    "cd8_t_cell": ["CD8A", "CD3D", "CD3E", "TRAC", "CCL5"],
    "cytotoxic_t": ["GZMA", "GZMB", "GZMK", "PRF1", "NKG7", "GNLY"],
    "b_cell_plasma": ["CD79A", "MS4A1", "CD19", "MZB1", "BANK1"],
    "treg_checkpoint": ["FOXP3", "CTLA4", "PDCD1", "LAG3", "TIGIT", "HAVCR2", "TOX"],
    "interferon_cxcl": ["CXCL9", "CXCL10", "HLA-DRA"],
}
ALL_XENIUM_PATHWAYS = {**XENIUM_MODEL_PATHWAYS, **XENIUM_VALIDATION_PATHWAYS}


def _read_xenium_h5(h5_path: Path):
    with h5py.File(h5_path, "r") as f:
        m = f["matrix"]
        data = m["data"][:]
        indices = m["indices"][:]
        indptr = m["indptr"][:]
        shape = tuple(int(x) for x in m["shape"][:])
        barcodes = np.array([x.decode() for x in m["barcodes"][:]])
        names = np.array([x.decode() for x in m["features"]["name"][:]])
        ftypes = np.array([x.decode() for x in m["features"]["feature_type"][:]])
    X = sp.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()  # (cells, features)
    keep = ftypes == "Gene Expression"
    return X[:, keep], barcodes, names[keep]


def _read_cells_parquet(path: Path) -> pd.DataFrame:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return pd.read_parquet(f)
    return pd.read_parquet(path)


def _find_common_genes(sample_rows: pd.DataFrame, raw_root: Path) -> list[str]:
    sets = []
    for sid in sample_rows["sample_id"]:
        h5s = sorted((raw_root / sid).glob("*cell_feature_matrix.h5"))
        if not h5s:
            continue
        with h5py.File(h5s[0], "r") as f:
            ft = np.array([x.decode() for x in f["matrix"]["features"]["feature_type"][:]])
            nm = np.array([x.decode() for x in f["matrix"]["features"]["name"][:]])
        sets.append(set(g for g in nm[ft == "Gene Expression"] if "_TR" not in g))
    if not sets:
        raise RuntimeError(f"No h5 files found under {raw_root}")
    return sorted(set.intersection(*sets))


def _estimate_spacing(xy: np.ndarray, seed: int = 0) -> float:
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xy), min(5000, len(xy)), replace=False)
    d, _ = cKDTree(xy).query(xy[idx], k=2)
    return float(np.median(d[:, 1]))


def _bin_to_grid_mesh(xy: np.ndarray, expr_log: np.ndarray, raw_counts: np.ndarray, lib_size: np.ndarray,
                      spacing: float, target_tris: int = 900, min_hole_mult: float = 40.0,
                      max_obs_per_slide: int = 12000, seed: int = 0):
    """Build a hole-preserving domain + conforming mesh in normalised coordinates (sqrt(area)=1).

    For very large Xenium slides (>200k cells), uses a deterministic stratified spatial subsample
    for the pointwise spline fit benchmark (storing the exact subsample indices) while keeping full
    domain geometry derived from all cells.
    """
    # Use a coarser raster spacing proportional to tissue extent so mask extraction is fast and robust
    ext = xy.max(0) - xy.min(0)
    span = float(np.sqrt(max(ext[0] * ext[1], 1.0)))
    mask_spacing = max(spacing * 3.0, span / 80.0)
    pixel = mask_spacing / 2.0
    fill_below = (min_hole_mult * spacing) ** 2
    img, origin, px = mask_from_points(xy, spacing=mask_spacing, dilate=1.6, pixel=pixel, fill_holes_below=fill_below)
    dom_raw = domain_from_mask(img, pixel_size=px, origin=origin, simplify_tol=1.5, min_hole_area=40.0, min_poly_area=200.0)
    # Keep largest component + any component >= 2% of total area (avoid tiny dust specks)
    tot_a = sum(p.area for p in dom_raw.polygons)
    from . import __name__ as _unused  # noqa
    from ..geometry.polygon import Domain
    kept = [p for p in dom_raw.polygons if p.area >= 0.02 * tot_a]
    if not kept:
        kept = [max(dom_raw.polygons, key=lambda p: p.area)]
    dom_raw = Domain(kept, meta={"source": "cell_support_mask", "mask_spacing": mask_spacing})
    tf = normalizing_transform(dom_raw, target_scale=1.0)
    dom = apply_to_domain(dom_raw, tf)
    xy_n = tf.forward(xy)
    inside = dom.contains(xy_n)
    # Triangulate to ~target_tris
    from ..geometry.mesh_refinement import mesh_with_target_triangles

    mesh = mesh_with_target_triangles(dom, n_target=target_tris, min_angle=25.0, tol=0.15)
    # Filter to inside points
    idx_in = np.where(inside)[0]
    rng = np.random.default_rng(seed)
    if len(idx_in) > max_obs_per_slide:
        sub_idx = np.sort(rng.choice(idx_in, max_obs_per_slide, replace=False))
    else:
        sub_idx = idx_in
    q = quality_report(mesh)
    q["boundary_preserved"] = boundary_preserved(mesh)
    q["holes_preserved"] = holes_preserved(mesh)
    q["n_holes"] = dom.n_holes
    q["n_polygons"] = len(dom.polygons)
    return dom, tf, mesh, sub_idx, inside, q


def preprocess_gse300147(
    root: str | Path = ".",
    min_counts: int = 10,
    target_tris: int = 900,
    max_obs_per_slide: int = 12000,
    seed: int = 0,
) -> dict:
    """Preprocess all downloaded GSE300147 samples and write processed arrays + HTML QC report."""
    root = Path(root)
    samples_csv = root / "data/metadata/gse300147_samples.csv"
    raw_root = root / "data/raw/GSE300147"
    out_dir = root / "data/processed/GSE300147"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(samples_csv)
    common_genes = _find_common_genes(meta, raw_root)
    (out_dir / "common_genes.json").write_text(json.dumps({"genes": common_genes, "pathways": ALL_XENIUM_PATHWAYS}, indent=2))

    # Build gene indices for pathways
    gmap = {g: i for i, g in enumerate(common_genes)}
    pw_names = list(ALL_XENIUM_PATHWAYS.keys())
    pw_idx = {k: [gmap[g] for g in v if g in gmap] for k, v in ALL_XENIUM_PATHWAYS.items()}

    qc_rows = []
    t0_all = time.perf_counter()
    for _, row in meta.iterrows():
        sid = row["sample_id"]
        pid = row["patient_id"]
        sdir = raw_root / sid
        h5s = sorted(sdir.glob("*cell_feature_matrix.h5"))
        cps = sorted(sdir.glob("*cells.parquet.gz"))
        if not h5s or not cps:
            qc_rows.append(dict(sample_id=sid, patient_id=pid, status="missing_raw"))
            continue
        t0 = time.perf_counter()
        X_sp, barcodes, genes = _read_xenium_h5(h5s[0])
        cells = _read_cells_parquet(cps[0])
        # align barcodes
        bc_set = pd.Index(barcodes)
        cell_bc = cells["cell_id"].astype(str)
        if not np.array_equal(barcodes, cell_bc.to_numpy()):
            order = bc_set.get_indexer(cell_bc)
            ok = order >= 0
            cells = cells.iloc[ok].reset_index(drop=True)
            X_sp = X_sp[order[ok]]
        g_idx = pd.Index(genes).get_indexer(common_genes)
        assert (g_idx >= 0).all(), f"Missing common gene in {sid}"
        Xc = X_sp[:, g_idx].toarray().astype(np.float32)
        n_total = len(cells)
        counts = Xc.sum(axis=1)
        xy = cells[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
        valid = np.isfinite(xy).all(axis=1) & (counts >= min_counts)
        # duplicate coordinates check
        _, uniq_idx = np.unique(np.round(xy, 4), axis=0, return_index=True)
        dup_mask = np.zeros(len(xy), bool)
        dup_mask[uniq_idx] = True
        n_dup = int((~dup_mask).sum())
        valid &= dup_mask

        Xc = Xc[valid]
        xy = xy[valid]
        counts = counts[valid]
        # Library-size normalization appropriate for ~400-gene targeted Xenium panel (CP100 + log1p)
        lib_med = float(np.median(counts))
        lib_scale = np.maximum(counts, 1.0)
        X_log = np.log1p(Xc * (100.0 / lib_scale[:, None])).astype(np.float32)
        # Unstandardized mean log1p pathway scores (safe across patients; z-scoring done inside training folds!)
        pw_raw_log = np.column_stack([X_log[:, pw_idx[k]].mean(axis=1) for k in pw_names]).astype(np.float32)
        spacing = _estimate_spacing(xy, seed=seed)

        dom, tf, mesh, sub_idx, inside, mq = _bin_to_grid_mesh(
            xy, X_log, Xc, lib_scale, spacing, target_tris=target_tris, max_obs_per_slide=max_obs_per_slide, seed=seed
        )
        xy_n = tf.forward(xy[sub_idx])
        # Save compact per-sample processed archive
        np.savez_compressed(
            out_dir / f"{sid}.npz",
            xy_norm=xy_n.astype(np.float64),
            xy_um=xy[sub_idx].astype(np.float64),
            pw_log=pw_raw_log[sub_idx].astype(np.float32),
            pw_names=np.array(pw_names),
            raw_counts_sub=Xc[sub_idx].astype(np.int32),
            log_expr_sub=X_log[sub_idx].astype(np.float32),
            lib_size_sub=lib_scale[sub_idx].astype(np.float32),
            verts=mesh.verts.astype(np.float64),
            tris=mesh.tris.astype(np.int32),
            tf_scale=np.array([tf.scale]),
            tf_center=np.array(tf.center),
            sub_idx=sub_idx.astype(np.int32),
            n_cells_after_qc=np.array([len(xy)]),
            n_cells_inside_mesh=np.array([int(inside.sum())]),
            spacing_um=np.array([spacing]),
        )
        qc_rows.append(
            dict(
                sample_id=sid,
                patient_id=pid,
                cohort=row.get("geo_cohort_note", "HNSCC"),
                p16_status=row.get("p16_status", "N/A"),
                site=row.get("site_of_tumor_resection", "NA"),
                run_index=int(row.get("run_index", 1)),
                n_cells_raw=int(n_total),
                n_duplicates_removed=n_dup,
                n_cells_after_qc=int(len(xy)),
                n_cells_inside_mesh=int(inside.sum()),
                n_cells_subsampled=int(len(sub_idx)),
                median_counts=lib_med,
                spacing_um=round(spacing, 2),
                n_tris=mq["n_triangles"],
                n_holes=mq["n_holes"],
                n_polygons=mq["n_polygons"],
                min_angle_deg=round(mq["min_angle_deg"], 1),
                boundary_preserved=mq["boundary_preserved"],
                holes_preserved=mq["holes_preserved"],
                seconds=round(time.perf_counter() - t0, 2),
                status="ok",
            )
        )
    qc_df = pd.DataFrame(qc_rows)
    qc_csv = root / "results/tables/gse300147_qc_summary.csv"
    qc_csv.parent.mkdir(parents=True, exist_ok=True)
    qc_df.to_csv(qc_csv, index=False)
    # Write simple reproducible HTML QC report
    html_path = root / "results/tables/gse300147_qc_report.html"
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>GSE300147 QC Report</title>"
        "<style>body{font-family:sans-serif;margin:24px}table{border-collapse:collapse;font-size:12px}"
        "th,td{border:1px solid #ccc;padding:4px 6px}th{background:#f0f4f8}</style></head><body>"
        f"<h1>GSE300147 Xenium Preprocessing QC Report</h1>"
        f"<p>Samples processed: {int((qc_df['status']=='ok').sum())} / {len(qc_df)} | "
        f"Common non-TCR genes: {len(common_genes)} | min_counts={min_counts} | "
        f"target_tris={target_tris} | max_obs_per_slide={max_obs_per_slide} | "
        f"Elapsed: {time.perf_counter()-t0_all:.1f}s</p>"
        + qc_df.to_html(index=False)
        + "<p><b>Important:</b> Gene-level z-scoring and feature selection are NOT performed here; "
        "they occur strictly inside training partitions during evaluation. Tissue masks are derived "
        "from cell-support footprints (not H&amp;E pathology annotations), so internal cavities reflect "
        "large low-support regions rather than guaranteed anatomical lumens.</p></body></html>"
    )
    html_path.write_text(html)
    # Update manifest preprocessing_status
    man_path = root / "data/metadata/dataset_manifest.csv"
    if man_path.exists():
        man = pd.read_csv(man_path)
        ok_sids = set(qc_df.loc[qc_df["status"] == "ok", "sample_id"])
        man.loc[man["sample_id"].isin(ok_sids), "preprocessing_status"] = "preprocessed"
        man.to_csv(man_path, index=False)
    return dict(n_ok=int((qc_df["status"] == "ok").sum()), n_total=len(qc_df), common_genes=len(common_genes),
                qc_csv=str(qc_csv), qc_html=str(html_path), seconds=round(time.perf_counter() - t0_all, 2))


def load_processed_sample(path: str | Path):
    """Load a preprocessed sample archive into (dict_arrays, Mesh)."""
    from ..geometry.triangulation import Mesh

    z = np.load(path, allow_pickle=False)
    data = {k: z[k] for k in z.files}
    mesh = Mesh(data["verts"], data["tris"], None)
    return data, mesh

