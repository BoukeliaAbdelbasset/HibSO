"""GEO (NCBI Gene Expression Omnibus) access: SOFT parsing and the GSE300147 Xenium HNSCC loader.

Everything about samples (titles, characteristics, supplementary files) is parsed from the real
GEO SOFT record at run time. Patient / technical-replicate grouping is *derived* from the sample
titles ("Patient N, run M") and cross-checked against per-sample characteristics; nothing is
hard-coded per sample.
"""
from __future__ import annotations

import csv
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import requests

from . import acquisition as acq
from .acquisition import UNAVAILABLE, FileTask

GEO_SOFT_URL = ("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ={targ}"
                "&form=text&view={view}")

GSE300147 = "GSE300147"
GSE300147_DATASET = "GSE300147_xenium_hnscc"

# roles downloaded per profile (role names come from classify_xenium_file)
CORE_ROLES = ("cell_feature_matrix", "cells", "cell_boundaries", "nucleus_boundaries")
H_E_ROLE = "he_image"
H_E_MAX_BYTES = 400 * 10**6          # post-Xenium H&E tif.gz (largest observed ~285 MB)
SKIP_ROLES_DEFAULT = ("morphology_image", "transcripts")   # huge: recorded, not downloaded


# ----------------------------------------------------------------------- SOFT parsing
def fetch_soft(acc: str, targ: str = "all", view: str = "full", retries: int = 5,
               session: Optional[requests.Session] = None) -> str:
    url = GEO_SOFT_URL.format(acc=acc, targ=targ, view=view)
    sess = session or requests.Session()
    last = ""
    for i in range(retries):
        try:
            r = sess.get(url, timeout=120, headers={"User-Agent": acq.USER_AGENT})
            if r.status_code == 200 and "^SERIES" in r.text or "^SAMPLE" in r.text:
                return r.text.replace("\r", "")
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 ** i)
    raise RuntimeError(f"could not fetch GEO SOFT for {acc}: {last}")


def parse_soft(text: str) -> dict:
    """Parse a GEO SOFT text into ``{'series': {...}, 'samples': {GSM: {...}}, 'platforms': {...}}``.

    Values are lists of strings (keys repeat in SOFT). Numbered keys such as
    ``Sample_supplementary_file_3`` are merged into ``Sample_supplementary_file``.
    """
    out: dict = {"series": {}, "samples": {}, "platforms": {}}
    cur: Optional[dict] = None
    for raw in text.replace("\r", "").split("\n"):
        line = raw.rstrip()
        if not line:
            continue
        if line.startswith("^"):
            kind, _, ident = line[1:].partition("=")
            kind, ident = kind.strip().upper(), ident.strip()
            bucket = {"SERIES": "series", "SAMPLE": "samples", "PLATFORM": "platforms"}.get(kind)
            if bucket is None:
                cur = None
                continue
            if bucket == "series":
                cur = out["series"].setdefault("_", {})
                cur.setdefault("accession", [ident])
            else:
                cur = out[bucket].setdefault(ident, {})
            continue
        if line.startswith("!") and cur is not None and "=" in line:
            k, _, v = line[1:].partition("=")
            k = re.sub(r"_\d+$", "", k.strip())
            cur.setdefault(k, []).append(v.strip())
    out["series"] = out["series"].get("_", {})
    return out


def parse_characteristics(values: list[str]) -> dict:
    d: dict = {}
    for v in values or []:
        if ":" in v:
            k, _, val = v.partition(":")
            d[k.strip().lower()] = val.strip()
        else:
            d.setdefault("_untagged", []).append(v)
    return d


# ------------------------------------------------------------ Xenium file classification
_ROLE_PATTERNS = [
    ("cell_feature_matrix", re.compile(r"cell_feature_matrix\.h5$")),
    ("cell_boundaries", re.compile(r"cell_boundaries\.parquet(\.gz)?$")),
    ("nucleus_boundaries", re.compile(r"nucleus_boundaries\.parquet(\.gz)?$")),
    ("cells", re.compile(r"_cells\.parquet(\.gz)?$")),
    ("transcripts", re.compile(r"transcripts\.parquet(\.gz)?$")),
    ("morphology_image", re.compile(r"morphology.*\.ome\.tif(\.gz)?$")),
    ("he_image", re.compile(r"\.tif(f)?(\.gz)?$")),     # any other tif => post-Xenium H&E (per GEO data_processing)
]


def classify_xenium_file(name: str) -> str:
    for role, pat in _ROLE_PATTERNS:
        if pat.search(name):
            return role
    return "other"


_RUN_RE = re.compile(r"^GSM\d+_(?P<run>[A-Za-z]+_\d+_\d+)_(?P<slide>[^_.]+(?:-\d)?)")


def parse_run_from_filename(name: str) -> tuple[str, str]:
    """('Nov_21_24', '230322') from ``GSM..._Nov_21_24_230322_cells.parquet.gz``; ('unavailable',..) if no match."""
    m = _RUN_RE.match(name)
    if not m:
        return UNAVAILABLE, UNAVAILABLE
    return m.group("run"), m.group("slide")


# ----------------------------------------------------------- patient / replicate grouping
_TITLE_RE = re.compile(r"^\s*Patient\s+(?P<patient>\d+)\s*,\s*run\s+(?P<run>\d+)\s*$", re.I)

CHAR_KEYS = ("p16 status", "recurrence", "pack years", "site of tumor resection")


def derive_sample_table(soft: dict, cohort_id: str = GSE300147) -> list[dict]:
    """Build the patient-to-sections table from the parsed SOFT.

    Grouping rule: sample title ``Patient N, run M`` -> patient number N, replicate run M. Sections
    with the same N are technical replicate sections of one patient (GEO series design text:
    'different tissue sections run on different days were analyzed as technical replicates').
    Per-patient characteristics (p16, recurrence, pack-years, site) are cross-checked; any
    disagreement within a patient is flagged in ``qc_flags``.
    """
    rows: list[dict] = []
    for gsm, rec in sorted(soft["samples"].items()):
        title = (rec.get("Sample_title") or [UNAVAILABLE])[0]
        m = _TITLE_RE.match(title)
        ch = parse_characteristics(rec.get("Sample_characteristics_ch1", []))
        files = rec.get("Sample_supplementary_file", [])
        run_date = slide = UNAVAILABLE
        for f in files:
            if classify_xenium_file(f) == "cell_feature_matrix":
                run_date, slide = parse_run_from_filename(Path(f).name)
        row = {
            "sample_id": gsm,
            "title": title,
            "source_name": (rec.get("Sample_source_name_ch1") or [UNAVAILABLE])[0],
            "patient_number": m.group("patient") if m else UNAVAILABLE,
            "patient_id": f"{cohort_id}_P{int(m.group('patient')):02d}" if m else UNAVAILABLE,
            "run_index": m.group("run") if m else UNAVAILABLE,
            "xenium_run_date": run_date,
            "xenium_slide_label": slide,
            "p16_status": ch.get("p16 status", UNAVAILABLE),
            "recurrence": ch.get("recurrence", UNAVAILABLE),
            "pack_years": ch.get("pack years", UNAVAILABLE),
            "site_of_tumor_resection": ch.get("site of tumor resection", UNAVAILABLE),
            "geo_platform": (rec.get("Sample_platform_id") or [UNAVAILABLE])[0],
            "geo_last_update": (rec.get("Sample_last_update_date") or [UNAVAILABLE])[0],
        }
        rows.append(row)

    by_patient: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["patient_id"] != UNAVAILABLE:
            by_patient[r["patient_id"]].append(r)
    for r in rows:
        flags: list[str] = []
        if r["patient_id"] == UNAVAILABLE:
            flags.append("title_not_parseable")
            r["technical_replicate_group"] = UNAVAILABLE
            r["n_sections_for_patient"] = UNAVAILABLE
        else:
            grp = by_patient[r["patient_id"]]
            r["technical_replicate_group"] = r["patient_id"]
            r["n_sections_for_patient"] = len(grp)
            for key, col in (("p16 status", "p16_status"), ("recurrence", "recurrence"),
                             ("pack years", "pack_years"), ("site", "site_of_tumor_resection"),
                             ("source", "source_name")):
                if len({g[col] for g in grp}) > 1:
                    flags.append(f"inconsistent_{col}_within_patient")
            if len({g["run_index"] for g in grp}) != len(grp):
                flags.append("duplicate_run_index")
        r["qc_flags"] = ";".join(flags) if flags else "none"
    return rows


def sample_files(soft: dict) -> dict[str, list[dict]]:
    """``{GSM: [{'name','url','role', 'sample_id'}...]}`` parsed from SOFT supplementary links."""
    out: dict[str, list[dict]] = {}
    for gsm, rec in soft["samples"].items():
        lst = []
        for u in rec.get("Sample_supplementary_file", []):
            if u.upper() == "NONE":
                continue
            https = acq.geo_ftp_to_https(u)
            name = https.rsplit("/", 1)[-1]
            lst.append({"name": name, "url": https, "role": classify_xenium_file(name), "sample_id": gsm})
        out[gsm] = lst
    return out


# ------------------------------------------------------------------------ selection
def select_tasks(files: dict[str, list[dict]], sizes: dict[str, Optional[int]], profile: str,
                 raw_dir: Path, raw_root: Path, smoke_n: int = 2) -> tuple[list[FileTask], dict]:
    """Choose files to download for the profile. Returns (tasks, decision_info)."""
    if profile == "smoke":
        # two samples with the smallest feature matrices, core files only (no H&E)
        cand = sorted(
            (min((sizes.get(f["url"]) or 10**12) for f in fl if f["role"] == "cell_feature_matrix"), gsm)
            for gsm, fl in files.items() if any(f["role"] == "cell_feature_matrix" for f in fl))
        chosen = [g for _, g in cand[:smoke_n]]
        roles = set(CORE_ROLES)
    else:
        chosen = sorted(files)
        roles = set(CORE_ROLES) | {H_E_ROLE}
    tasks: list[FileTask] = []
    skipped: list[dict] = []
    for gsm in chosen:
        for f in files[gsm]:
            sz = sizes.get(f["url"])
            ok = f["role"] in roles
            if f["role"] == H_E_ROLE and sz is not None and sz > H_E_MAX_BYTES:
                ok = False
            if ok:
                dest = raw_dir / gsm / f["name"]
                tasks.append(FileTask(url=f["url"], dest=dest, key=str(dest.relative_to(raw_root)),
                                      expected_size=sz, role=f["role"], sample_id=gsm))
            else:
                skipped.append({"sample_id": gsm, "name": f["name"], "role": f["role"], "size": sz})
    return tasks, {"selected_samples": chosen, "not_downloaded": skipped}


# ---------------------------------------------------------------------------- sync
def _write_csv(path: Path, rows: list[dict], fields: Optional[list[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sync_gse300147(profile: str, p: dict, state: acq.StateStore, workers: int = 3,
                   dry_run: bool = False) -> tuple[list[dict], dict]:
    from . import validation as val

    raw_root: Path = p["raw"]
    raw_dir = raw_root / "GSE300147"
    raw_dir.mkdir(parents=True, exist_ok=True)
    soft_path = raw_dir / "GSE300147_family_full.soft.txt"
    try:
        text = fetch_soft(GSE300147)
        soft_path.write_text(text)
    except RuntimeError:
        if not soft_path.exists():
            raise
        acq.log.warning("using cached SOFT %s", soft_path)
        text = soft_path.read_text()
    soft = parse_soft(text)
    sample_rows = derive_sample_table(soft)
    series = soft["series"]
    files = sample_files(soft)

    # sizes by HEAD (reported & used as expected_size)
    sizes: dict[str, Optional[int]] = {}
    sess = requests.Session()
    for gsm, fl in files.items():
        for f in fl:
            try:
                sizes[f["url"]] = acq.remote_size(f["url"], sess)
            except (requests.RequestException, acq.DownloadError) as e:
                sizes[f["url"]] = None
                acq.log.warning("HEAD failed %s: %s", f["name"], e)

    tasks, decision = select_tasks(files, sizes, profile, raw_dir, raw_root)
    need = sum(t.expected_size or 0 for t in tasks if not acq.is_complete(t, state))
    ok, free = acq.check_disk_space(raw_root, need)
    info: dict = {"errors": [], "n_samples_in_geo": len(files), "profile_samples": decision["selected_samples"],
                  "planned_bytes_to_download": need, "free_bytes": free, "disk_ok": ok,
                  "series_title": (series.get("Series_title") or [UNAVAILABLE])[0],
                  "series_last_update": (series.get("Series_last_update_date") or [UNAVAILABLE])[0]}
    if not ok:
        info["errors"].append("insufficient disk space")
        return [], info

    # inventory of every GEO file with size + decision
    sel_keys = {t.url for t in tasks}
    inv = []
    for gsm, fl in sorted(files.items()):
        for f in fl:
            inv.append({"sample_id": gsm, "file_name": f["name"], "role": f["role"], "url": f["url"],
                        "size_bytes": sizes.get(f["url"], None) if sizes.get(f["url"]) is not None else UNAVAILABLE,
                        "download_selected": "true" if f["url"] in sel_keys else "false"})
    if dry_run:
        info["planned_files"] = len(tasks)
        return [], info
    _write_csv(p["meta"] / "gse300147_file_inventory.csv", inv)

    results = acq.download_many(tasks, state, workers=workers)
    info["download_results"] = {s: sum(r.status == s for r in results)
                                for s in ("downloaded", "resumed", "skipped_complete", "failed", "denied")}
    info["bytes_on_disk"] = sum(r.size for r in results if r.status in ("downloaded", "resumed", "skipped_complete"))
    info["errors"] += [f"{r.key}: {r.error}" for r in results if r.status in ("failed", "denied")]

    # per-sample validation
    by_sample: dict[str, dict] = {}
    for gsm in decision["selected_samples"]:
        gdir = raw_dir / gsm
        by_sample[gsm] = val.validate_xenium_sample(gdir, gsm)
    info["sample_validation"] = by_sample

    # patient-to-sections table (full table for all 18 GSMs, independent of profile)
    for r in sample_rows:
        v = by_sample.get(r["sample_id"], {})
        gfiles = files.get(r["sample_id"], [])
        r["n_cells_h5"] = v.get("n_cells", UNAVAILABLE)
        r["n_gene_expression_features"] = v.get("n_gene_features", UNAVAILABLE)
        r["has_he_tif_in_geo"] = "true" if any(f["role"] == H_E_ROLE for f in gfiles) else "false"
        r["downloaded"] = "true" if r["sample_id"] in by_sample else "false"
        r["geo_cohort_note"] = ("ameloblastoma (non-HNSCC); title says 'Patient 10'"
                                if "ameloblastoma" in r["source_name"].lower() else "HNSCC")
    _write_csv(p["meta"] / "gse300147_samples.csv", sample_rows)

    # manifest rows: one per sample
    rows: list[dict] = []
    for r in sample_rows:
        gsm = r["sample_id"]
        if gsm not in by_sample:
            continue
        v = by_sample[gsm]
        h5 = next((t for t in tasks if t.sample_id == gsm and t.role == "cell_feature_matrix"), None)
        st = state.get(h5.key) if h5 else None
        he_present = r["has_he_tif_in_geo"] == "true"
        he_downloaded = any(t.sample_id == gsm and t.role == H_E_ROLE and acq.is_complete(t, state) for t in tasks)
        rows.append({
            "dataset_name": GSE300147_DATASET, "accession": f"{GSE300147}/{gsm}",
            "source_url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gsm}",
            "dataset_version": f"GEO last update {r['geo_last_update']}",
            "download_date": (st or {}).get("downloaded_at", UNAVAILABLE)[:10] if st else UNAVAILABLE,
            "source_license": "unverified (GEO states no explicit license)",
            "redistributable": "false", "sample_id": gsm, "patient_id": r["patient_id"],
            "cohort_id": GSE300147,
            "tissue_type": r["site_of_tumor_resection"],
            "cancer_type": ("ameloblastoma" if "ameloblastoma" in r["source_name"].lower() else "HNSCC"),
            "platform": "Xenium In Situ Analyzer (GPL33762)", "assay": "Xenium V1 targeted (477-plex per GEO)",
            "sample_type": "fresh-frozen OCT tissue section",
            "gene_count": v.get("n_gene_features", UNAVAILABLE),
            "spot_or_cell_count": v.get("n_cells", UNAVAILABLE),
            "has_histology": "true" if he_downloaded else ("remote_only" if he_present else "false"),
            "has_coordinates": "true" if v.get("has_centroids") else UNAVAILABLE,
            "has_raw_counts": "true" if v.get("integer_counts") else UNAVAILABLE,
            "has_clinical_outcomes": UNAVAILABLE,
            "technical_replicate_group": r["technical_replicate_group"],
            "local_path": str(h5.dest.relative_to(p["root"])) if h5 else UNAVAILABLE,
            "sha256": (st or {}).get("sha256", UNAVAILABLE),
            "preprocessing_status": "raw_downloaded_validated" if v.get("ok") else "raw_downloaded_validation_failed",
        })

    acq.write_provenance(p["meta"] / "gse300147_provenance.json", {
        "dataset": GSE300147_DATASET, "accession": GSE300147, "profile": profile,
        "series_title": info["series_title"], "series_last_update": info["series_last_update"],
        "soft_url": GEO_SOFT_URL.format(acc=GSE300147, targ="all", view="full"),
        "soft_sha256": acq.sha256_file(soft_path),
        "license": "unverified (GEO states no explicit license); not redistributed",
        "selected_roles": sorted(set(CORE_ROLES) | {H_E_ROLE}),
        "not_downloaded_by_default": list(SKIP_ROLES_DEFAULT),
        "files": {t.key: state.get(t.key) for t in tasks},
        "n_not_downloaded_files": len(decision["not_downloaded"]),
        "download_results": info["download_results"],
    })
    return rows, info

