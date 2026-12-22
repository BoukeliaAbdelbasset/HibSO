"""Integrity & consistency validation of downloaded files."""
from __future__ import annotations

import gzip
import io
import json
import zlib
from pathlib import Path
from typing import Optional

import numpy as np

from . import acquisition as acq
from .acquisition import UNAVAILABLE

EXPECTED_GSE300147_PANEL = 477       # stated in the GEO series summary (377 + 100 custom)


# ------------------------------------------------------------------- parquet / h5 helpers
def parquet_num_rows(path: Path) -> int:
    """Row count of a (optionally gzip-wrapped) parquet file."""
    import pyarrow.parquet as pq
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            buf = io.BytesIO(fh.read())
        return pq.ParquetFile(buf).metadata.num_rows
    return pq.ParquetFile(path).metadata.num_rows


def parquet_columns(path: Path) -> list[str]:
    import pyarrow.parquet as pq
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            buf = io.BytesIO(fh.read())
        return list(pq.ParquetFile(buf).schema_arrow.names)
    return list(pq.ParquetFile(path).schema_arrow.names)


def read_parquet_gz(path: Path, columns: Optional[list[str]] = None):
    import pyarrow.parquet as pq
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            buf = io.BytesIO(fh.read())
        return pq.read_table(buf, columns=columns)
    return pq.read_table(path, columns=columns)


def gzip_integrity(path: Path, chunk: int = 16 * 1024 * 1024) -> tuple[bool, int, bytes]:
    """Stream-decompress a .gz fully (CRC-checked). Returns (ok, uncompressed_bytes, first16)."""
    n = 0
    head = b""
    try:
        with gzip.open(path, "rb") as fh:
            while True:
                b = fh.read(chunk)
                if not b:
                    break
                if not head:
                    head = b[:16]
                n += len(b)
        return True, n, head
    except (OSError, EOFError, zlib.error):
        return False, n, head


def inspect_10x_h5(path: Path) -> dict:
    """Read a 10x ``cell_feature_matrix.h5`` (CSC, features x barcodes)."""
    import h5py
    out: dict = {"ok": False}
    with h5py.File(path, "r") as f:
        m = f["matrix"]
        shape = [int(x) for x in m["shape"][:]]
        ftype = [x.decode() if isinstance(x, bytes) else str(x) for x in m["features/feature_type"][:]]
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in m["features/name"][:]]
        n_feat, n_cells = shape
        data = m["data"]
        sample = data[: min(len(data), 1_000_000)]
        out.update({
            "ok": True, "n_features_total": n_feat, "n_cells": n_cells,
            "feature_types": {t: ftype.count(t) for t in sorted(set(ftype))},
            "n_gene_features": ftype.count("Gene Expression"),
            "data_dtype": str(data.dtype), "nnz": int(data.shape[0]),
            "integer_counts": bool(np.issubdtype(data.dtype, np.integer) or np.all(np.mod(sample, 1) == 0)),
            "min_value": float(sample.min()) if len(sample) else 0.0,
            "duplicate_gene_names": int(ftype.count("Gene Expression")
                                        - len({n for n, t in zip(names, ftype) if t == "Gene Expression"})),
            "n_barcodes": int(m["barcodes"].shape[0]),
        })
    return out


# ------------------------------------------------------------------------ Xenium sample
def validate_xenium_sample(gdir: Path, gsm: str, expected_panel: int = EXPECTED_GSE300147_PANEL) -> dict:
    """Validate the files of one Xenium sample directory (as downloaded from GEO)."""
    from .geo import classify_xenium_file
    gdir = Path(gdir)
    res: dict = {"sample_id": gsm, "ok": False, "problems": [], "warnings": []}
    files = {classify_xenium_file(p.name): p for p in gdir.glob("*") if p.is_file() and not p.name.endswith(".part")}
    res["files_present"] = sorted(files)
    h5p = files.get("cell_feature_matrix")
    if h5p is None:
        res["problems"].append("cell_feature_matrix.h5 missing")
        return res
    try:
        h = inspect_10x_h5(h5p)
        res.update({k: h[k] for k in ("n_cells", "n_gene_features", "n_features_total", "feature_types",
                                      "integer_counts", "data_dtype", "nnz")})
    except Exception as e:  # noqa: BLE001
        res["problems"].append(f"h5 unreadable: {type(e).__name__}: {e}")
        return res
    if res["n_gene_features"] != expected_panel:
        res["warnings"].append(f"gene features = {res['n_gene_features']} (GEO text says {expected_panel})")
    if not res["integer_counts"]:
        res["warnings"].append("matrix data not integer-valued")

    cp = files.get("cells")
    if cp is not None:
        try:
            cols = parquet_columns(cp)
            res["cells_parquet_rows"] = parquet_num_rows(cp)
            res["has_centroids"] = "x_centroid" in cols and "y_centroid" in cols
            if res["cells_parquet_rows"] != res["n_cells"]:
                res["problems"].append(f"cells.parquet rows {res['cells_parquet_rows']} != h5 cells {res['n_cells']}")
        except Exception as e:  # noqa: BLE001
            res["problems"].append(f"cells.parquet unreadable: {type(e).__name__}: {e}")
    else:
        res["problems"].append("cells.parquet.gz missing")
    for role in ("cell_boundaries", "nucleus_boundaries"):
        bp = files.get(role)
        if bp is None:
            res["warnings"].append(f"{role} missing")
            continue
        try:
            tbl = read_parquet_gz(bp, columns=["cell_id"])
            ids = tbl.column("cell_id").to_numpy(zero_copy_only=False)
            res[f"{role}_vertex_rows"] = int(len(ids))
            res[f"{role}_n_cells"] = int(len(np.unique(ids)))
            if res[f"{role}_n_cells"] > res["n_cells"]:
                res["warnings"].append(f"{role}: more cell ids than cells")
        except Exception as e:  # noqa: BLE001
            res["problems"].append(f"{role} unreadable: {type(e).__name__}: {e}")
    hp = files.get("he_image")
    if hp is not None:
        ok, n, head = gzip_integrity(hp)
        res["he_gzip_ok"] = ok
        res["he_is_tiff"] = head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
        if not (ok and res["he_is_tiff"]):
            res["problems"].append("H&E tif.gz failed gzip CRC or TIFF-magic check")
    res["ok"] = not res["problems"]
    return res


# ------------------------------------------------------------------------ HEST sample
def validate_hest_sample(hdir: Path, sample_id: str) -> dict:
    res: dict = {"sample_id": sample_id, "ok": False, "problems": []}
    h5ad = Path(hdir) / "st" / f"{sample_id}.h5ad"
    if not h5ad.exists():
        res["problems"].append("st h5ad missing")
        return res
    try:
        import anndata as ad
        a = ad.read_h5ad(h5ad, backed="r")
        blk = a.X[: min(200, a.n_obs)]
        blk = blk.toarray() if hasattr(blk, "toarray") else np.asarray(blk)
        res.update({"n_spots": int(a.n_obs), "n_genes": int(a.n_vars),
                    "has_spatial": "spatial" in a.obsm,
                    "integer_counts": bool(np.all(np.mod(blk, 1) == 0))})
        a.file.close()
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["problems"].append(f"h5ad unreadable: {type(e).__name__}: {e}")
    return res


# ---------------------------------------------------------------------------- all
def validate_all(root: Path) -> dict:
    from .manifest import check_manifest_contract
    p = acq._paths(root)
    report: dict = {"root": str(root), "checked_at": acq.utc_now(), "ok": True, "sections": {}}
    state = acq.StateStore(p["state"])

    inc = acq.find_incomplete(p["raw"], state)
    report["sections"]["incomplete_or_inconsistent_files"] = inc
    if inc:
        report["ok"] = False

    if p["manifest"].exists():
        prob = check_manifest_contract(p["manifest"])
        report["sections"]["manifest_contract"] = prob or "ok"
        if prob:
            report["ok"] = False
    else:
        report["sections"]["manifest_contract"] = "manifest not found (run `dasso data sync` first)"
        report["ok"] = False

    # sha256 spot re-verification of all state entries (cheap relative to download)
    bad_hash = []
    for key, ent in state.items().items():
        f = p["raw"] / key
        if f.exists() and f.stat().st_size == ent.get("size"):
            if acq.sha256_file(f) != ent.get("sha256"):
                bad_hash.append(key)
    report["sections"]["sha256_mismatch"] = bad_hash
    if bad_hash:
        report["ok"] = False

    g = p["raw"] / "GSE300147"
    xen = {}
    if g.exists():
        for d in sorted(g.glob("GSM*")):
            xen[d.name] = validate_xenium_sample(d, d.name)
    report["sections"]["GSE300147"] = xen
    if any(not v["ok"] for v in xen.values()):
        report["ok"] = False
    h = p["raw"] / "hest"
    if h.exists():
        hs = {}
        for f in sorted((h / "st").glob("*.h5ad")):
            hs[f.stem] = validate_hest_sample(h, f.stem)
        report["sections"]["HEST"] = hs
        if any(not v["ok"] for v in hs.values()):
            report["ok"] = False
    report["sections"]["note"] = ("GEO provides no cell counts; cell counts are cross-checked between "
                                  "h5 barcodes and cells.parquet.gz rows, gene count against the 477 stated in the series summary")
    return report
