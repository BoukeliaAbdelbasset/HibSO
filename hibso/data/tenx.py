"""10x Genomics-related additional datasets (paired cross-resolution breast cancer).

Paired dataset used here: Janesick et al. 2023 (Nat Commun), GEO SuperSeries GSE243280 =
GSE243168 (Xenium) + GSE243275 (scRNA-seq + Visium CytAssist). GEO's overall design states that
5 um serial sections of the *same* FFPE block ("Sample #1") were used for two Xenium and two
Visium CytAssist replicates. Which Xenium replicate is closest to the (single deposited) Visium
section is NOT stated; the pairing is therefore "same block, serial sections", not "same section".
"""
from __future__ import annotations

import csv
import tarfile
import zipfile
from pathlib import Path
from typing import Optional

import requests

from . import acquisition as acq
from .acquisition import UNAVAILABLE, FileTask
from . import geo

JANESICK_DATASET = "GSE243280_janesick_breast_paired"
XENIUM_SERIES, VISIUM_SERIES = "GSE243168", "GSE243275"
XENIUM_GSM, VISIUM_GSM = "GSM7780153", "GSM7782699"      # Xenium Rep 1, Visium CytAssist (looked up in GEO titles)
MAX_PAIRED_BYTES = 10 * 10**9
# suffix patterns selected for download (everything else is recorded, not downloaded)
XENIUM_WANTED = ("_outs.zip", "_gene_panel.json.gz", "_panel.tsv.gz")
VISIUM_WANTED = ("_filtered_feature_bc_matrix.h5", "_spatial.tar.gz", "_cytassist_image.tif.gz",
                 "_probe_set.csv.gz")


def _series_samples(acc: str) -> dict:
    return geo.parse_soft(geo.fetch_soft(acc, targ="all", view="brief"))


def select_janesick_files() -> tuple[dict, dict]:
    """Return ({'xenium': [...], 'visium': [...]}, titles) from live GEO metadata."""
    out: dict = {}
    titles: dict = {}
    for tag, acc, gsm, wanted in (("xenium", XENIUM_SERIES, XENIUM_GSM, XENIUM_WANTED),
                                  ("visium", VISIUM_SERIES, VISIUM_GSM, VISIUM_WANTED)):
        soft = _series_samples(acc)
        rec = soft["samples"].get(gsm)
        if rec is None:
            raise RuntimeError(f"{gsm} not found in {acc}")
        titles[gsm] = (rec.get("Sample_title") or [UNAVAILABLE])[0]
        lst = []
        for u in rec.get("Sample_supplementary_file", []):
            https = acq.geo_ftp_to_https(u)
            name = https.rsplit("/", 1)[-1]
            if any(name.endswith(w) for w in wanted):
                lst.append({"name": name, "url": https, "sample_id": gsm})
        out[tag] = lst
    return out, titles


def sync_janesick(p: dict, state: acq.StateStore, workers: int = 2, dry_run: bool = False) -> tuple[list[dict], dict]:
    from . import validation as val
    raw_root: Path = p["raw"]
    base = raw_root / "janesick_breast_paired"
    sel, titles = select_janesick_files()
    sess = requests.Session()
    tasks: list[FileTask] = []
    for tag in ("xenium", "visium"):
        for f in sel[tag]:
            sz = acq.remote_size(f["url"], sess)
            dest = base / f["sample_id"] / f["name"]
            tasks.append(FileTask(f["url"], dest, str(dest.relative_to(raw_root)), expected_size=sz,
                                  role=tag, sample_id=f["sample_id"]))
    total = sum(t.expected_size or 0 for t in tasks)
    info: dict = {"errors": [], "planned_bytes": total, "titles": titles,
                  "files": [t.key for t in tasks]}
    if total > MAX_PAIRED_BYTES:
        info["errors"].append(f"planned {total} bytes exceeds {MAX_PAIRED_BYTES}; not downloading")
        return [], info
    need = sum(t.expected_size or 0 for t in tasks if not acq.is_complete(t, state))
    ok, free = acq.check_disk_space(raw_root, need)
    if not ok:
        info["errors"].append("insufficient disk space")
        return [], info
    if dry_run:
        return [], info
    results = acq.download_many(tasks, state, workers=workers)
    info["download_results"] = {s: sum(r.status == s for r in results)
                                for s in ("downloaded", "resumed", "skipped_complete", "failed", "denied")}
    info["errors"] += [f"{r.key}: {r.error}" for r in results if r.status in ("failed", "denied")]

    rows: list[dict] = []
    # --- Xenium: extract only matrix + cells from outs.zip for validation
    xdir = base / XENIUM_GSM
    zips = list(xdir.glob("*_outs.zip"))
    xval: dict = {"ok": False}
    if zips:
        ex = xdir / "extracted"
        ex.mkdir(exist_ok=True)
        with zipfile.ZipFile(zips[0]) as z:
            names = z.namelist()
            info["xenium_zip_members_sample"] = names[:30]
            for want in ("cell_feature_matrix.h5", "cells.parquet"):
                m = next((n for n in names if n.endswith(want)), None)
                if m and not (ex / want).exists():
                    with z.open(m) as src, open(ex / want, "wb") as dst:
                        while True:
                            b = src.read(8 * 1024 * 1024)
                            if not b:
                                break
                            dst.write(b)
        try:
            h = val.inspect_10x_h5(ex / "cell_feature_matrix.h5")
            xval = {"ok": True, **h}
            if (ex / "cells.parquet").exists():
                xval["cells_parquet_rows"] = val.parquet_num_rows(ex / "cells.parquet")
        except Exception as e:  # noqa: BLE001
            xval = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    info["xenium_validation"] = xval
    zt = next((t for t in tasks if t.role == "xenium" and t.key.endswith("_outs.zip")), None)
    zst = state.get(zt.key) if zt else None
    rows.append({
        "dataset_name": JANESICK_DATASET, "accession": f"{XENIUM_SERIES}/{XENIUM_GSM}",
        "source_url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={XENIUM_GSM}",
        "dataset_version": "GEO public Oct 09 2023", "download_date": (zst or {}).get("downloaded_at", "")[:10] or UNAVAILABLE,
        "source_license": "unverified (GEO states no explicit license)", "redistributable": "false",
        "sample_id": XENIUM_GSM, "patient_id": UNAVAILABLE, "cohort_id": "GSE243280",
        "tissue_type": "breast", "cancer_type": "breast cancer (ER+/HER2+/PR-, per GEO design text for Sample #1)",
        "platform": "Xenium In Situ", "assay": "Xenium targeted panel (313 genes per publication; confirm from panel file)",
        "sample_type": "FFPE 5um section",
        "gene_count": xval.get("n_gene_features", UNAVAILABLE), "spot_or_cell_count": xval.get("n_cells", UNAVAILABLE),
        "has_histology": "remote_only", "has_coordinates": "true" if xval.get("ok") else UNAVAILABLE,
        "has_raw_counts": "true" if xval.get("integer_counts") else UNAVAILABLE,
        "has_clinical_outcomes": UNAVAILABLE,
        "technical_replicate_group": "GSE243280_sample1_block_serial_sections",
        "local_path": str(zips[0].relative_to(p["root"])) if zips else UNAVAILABLE,
        "sha256": (zst or {}).get("sha256", UNAVAILABLE),
        "preprocessing_status": "raw_downloaded_validated" if xval.get("ok") else "raw_downloaded_validation_failed",
    })
    # --- Visium CytAssist
    vh5 = next((t for t in tasks if t.role == "visium" and t.key.endswith("_filtered_feature_bc_matrix.h5")), None)
    vval: dict = {"ok": False}
    if vh5 and vh5.dest.exists():
        try:
            vval = {"ok": True, **val.inspect_10x_h5(vh5.dest)}
        except Exception as e:  # noqa: BLE001
            vval = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    spt = next((t for t in tasks if t.key.endswith("_spatial.tar.gz")), None)
    if spt and spt.dest.exists():
        with tarfile.open(spt.dest) as tf:
            vval["spatial_tar_members"] = tf.getnames()[:20]
    info["visium_validation"] = vval
    vst = state.get(vh5.key) if vh5 else None
    rows.append({
        "dataset_name": JANESICK_DATASET, "accession": f"{VISIUM_SERIES}/{VISIUM_GSM}",
        "source_url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={VISIUM_GSM}",
        "dataset_version": "GEO public Oct 09 2023", "download_date": (vst or {}).get("downloaded_at", "")[:10] or UNAVAILABLE,
        "source_license": "unverified (GEO states no explicit license)", "redistributable": "false",
        "sample_id": VISIUM_GSM, "patient_id": UNAVAILABLE, "cohort_id": "GSE243280",
        "tissue_type": "breast", "cancer_type": "breast cancer (ER+/HER2+/PR-, per GEO design text for Sample #1)",
        "platform": "Visium CytAssist", "assay": "Visium CytAssist Spatial Gene Expression (probe-based, FFPE)",
        "sample_type": "FFPE 5um section",
        "gene_count": vval.get("n_gene_features", UNAVAILABLE), "spot_or_cell_count": vval.get("n_cells", UNAVAILABLE),
        "has_histology": "true", "has_coordinates": "true" if spt and spt.dest.exists() else UNAVAILABLE,
        "has_raw_counts": "true" if vval.get("integer_counts") else UNAVAILABLE,
        "has_clinical_outcomes": UNAVAILABLE,
        "technical_replicate_group": "GSE243280_sample1_block_serial_sections",
        "local_path": str(vh5.dest.relative_to(p["root"])) if vh5 else UNAVAILABLE,
        "sha256": (vst or {}).get("sha256", UNAVAILABLE),
        "preprocessing_status": "raw_downloaded_validated" if vval.get("ok") else "raw_downloaded_validation_failed",
    })
    acq.write_provenance(p["meta"] / "janesick_paired_provenance.json", {
        "dataset": JANESICK_DATASET, "series": [XENIUM_SERIES, VISIUM_SERIES, "GSE243280"],
        "pairing_statement_from_geo": "5 um sections from Sample #1 of one FFPE block; two replicate sections each for Visium CytAssist and Xenium",
        "pairing_caveat": "GEO does not state which Xenium replicate is adjacent to the deposited Visium section",
        "titles": titles, "files": {t.key: state.get(t.key) for t in tasks},
        "xenium_validation": xval, "visium_validation": vval,
        "license": "unverified (GEO states no explicit license); not redistributed"})
    return rows, info


INVESTIGATION_FIELDS = ["dataset", "accession", "modality", "tissue", "documented_pairing", "approx_size_bytes",
                        "source_url", "license", "verified_by", "decision", "notes"]


def investigation_rows() -> list[dict]:
    """Facts below were read from live GEO/HTTP HEAD responses on 2026-12-19; unverified items say so."""
    g = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="
    f = "https://ftp.ncbi.nlm.nih.gov/geo/samples/"
    return [
        {"dataset": "Janesick 2023 Xenium Rep1 (FFPE breast cancer, Sample #1)", "accession": "GSE243168/GSM7780153",
         "modality": "Xenium", "tissue": "breast cancer", "documented_pairing": "serial 5um sections of same FFPE block as Visium GSM7782699 (GEO overall design)",
         "approx_size_bytes": 9861155708, "source_url": g + "GSM7780153", "license": "unverified (GEO states none)",
         "verified_by": "GEO SOFT + HTTP HEAD", "decision": "download in 'full' profile (outs.zip + panel/homography)",
         "notes": "outs.zip 9.86 GB; Post-Xenium H&E 1.43 GB not downloaded"},
        {"dataset": "Janesick 2023 Xenium Rep2", "accession": "GSE243168/GSM7780154", "modality": "Xenium",
         "tissue": "breast cancer", "documented_pairing": "same block as Rep1 (GEO design)", "approx_size_bytes": 8485773704,
         "source_url": g + "GSM7780154", "license": "unverified (GEO states none)", "verified_by": "GEO SOFT + HTTP HEAD",
         "decision": "not downloaded (size; Rep1 suffices)", "notes": ""},
        {"dataset": "Janesick 2023 Xenium Sample 2", "accession": "GSE243168/GSM7780155", "modality": "Xenium",
         "tissue": "breast cancer (second block, ER-/HER2+/PR-)", "documented_pairing": "none documented to a Visium section",
         "approx_size_bytes": 8039260293, "source_url": g + "GSM7780155", "license": "unverified (GEO states none)",
         "verified_by": "GEO SOFT + HTTP HEAD", "decision": "not downloaded", "notes": ""},
        {"dataset": "Janesick 2023 Visium CytAssist", "accession": "GSE243275/GSM7782699", "modality": "Visium CytAssist",
         "tissue": "breast cancer", "documented_pairing": "same block as Xenium Rep1/Rep2 (GEO design text)",
         "approx_size_bytes": 33301941 + 34479952 + 22951269 + 1673097, "source_url": g + "GSM7782699",
         "license": "unverified (GEO states none)", "verified_by": "GEO SOFT + HTTP HEAD",
         "decision": "download in 'full' profile (filtered h5, spatial.tar.gz, cytassist image, probe set)",
         "notes": "tissue_image.tif.gz (693 MB) and cloupe (909 MB) not downloaded"},
        {"dataset": "10x Genomics website datasets (Visium HD / Xenium Prime / CytAssist breast)", "accession": "n/a",
         "modality": "Visium HD / Xenium / Visium", "tissue": "breast", "documented_pairing": "UNVERIFIED",
         "approx_size_bytes": UNAVAILABLE, "source_url": "https://www.10xgenomics.com/datasets",
         "license": "UNVERIFIED (not read; HTTP 429 returned to automated requests)", "verified_by": "not verified",
         "decision": "not downloaded", "notes": "10x pages rate-limited (HTTP 429); not retried/bypassed. Use the GEO deposit above."},
    ]


def write_investigation_table(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=INVESTIGATION_FIELDS)
        w.writeheader()
        w.writerows(investigation_rows())
