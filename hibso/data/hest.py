"""HEST-1k (MahmoodLab/hest on HuggingFace; CC BY-NC-SA 4.0; gated 'auto').

Access policy: the token is read from ``HF_TOKEN`` or (fallback) the user's own configured
``huggingface_hub`` login (``huggingface_hub.get_token()``). It is never printed, logged or stored.
If the gated repo returns 401/403 (terms not accepted for this account), NOTHING is bypassed:
the denial is recorded in ``data/metadata/hest_access_status.json`` and the dataset is skipped.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

from . import acquisition as acq
from .acquisition import UNAVAILABLE

REPO_ID = "MahmoodLab/hest"
HEST_DATASET = "HEST-1k"
HEST_LICENSE = "CC BY-NC-SA 4.0 (gated on HuggingFace, terms acceptance required)"
METADATA_CSV_RE = re.compile(r"^HEST_v(\d+)_(\d+)_(\d+)\.csv$")

# per-sample files to fetch (WSIs / patches / cellvit are huge and NOT fetched)
SAMPLE_FILE_TEMPLATES = (
    "st/{id}.h5ad",
    "metadata/{id}.json",
    "tissue_seg/{id}_contours.geojson",
    "tissue_seg/{id}_vis.jpg",
    "spatial_plots/{id}_spatial_plots.png",
    "thumbnails/{id}_downscaled_fullres.jpeg",
)

# priority organs, matched case-insensitively as substrings of the metadata 'organ' column
PRIORITY_ORGANS = ("breast", "bowel", "lung", "pancreas", "liver", "head", "neck", "lip", "oral", "tongue",
                   "kidney", "skin", "brain", "lymph", "heart", "prostate", "ovary", "uterus", "bladder")


def get_hf_token() -> Optional[str]:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:  # noqa: BLE001
        return None


def token_source() -> str:
    if os.environ.get("HF_TOKEN"):
        return "env:HF_TOKEN"
    return "huggingface_hub login" if get_hf_token() else "none"


def repo_listing(token: Optional[str] = None) -> dict:
    """Public file listing (works without terms acceptance): revision, license, file sizes."""
    from huggingface_hub import HfApi
    info = HfApi(token=token).dataset_info(REPO_ID, files_metadata=True)
    files = {s.rfilename: s.size for s in info.siblings}
    return {"sha": info.sha, "last_modified": str(info.last_modified), "gated": str(info.gated),
            "license": (info.card_data or {}).get("license", UNAVAILABLE) if info.card_data else UNAVAILABLE,
            "files": files}


def latest_metadata_csv(files) -> Optional[str]:
    best = None
    for f in files:
        m = METADATA_CSV_RE.match(f)
        if m:
            v = tuple(int(x) for x in m.groups())
            if best is None or v > best[0]:
                best = (v, f)
    return best[1] if best else None


def check_access(listing: dict, local_dir: Path, token: Optional[str]) -> dict:
    """Try to download the small metadata CSV; classify the outcome (never bypasses a gate)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    csv_name = latest_metadata_csv(listing["files"])
    st = {"checked_at": acq.utc_now(), "repo": REPO_ID, "revision": listing["sha"],
          "metadata_csv": csv_name or UNAVAILABLE, "token_source": token_source(),
          "authorized": False, "reason": ""}
    if csv_name is None:
        st["reason"] = "no HEST_v*.csv in repo listing"
        return st
    try:
        path = hf_hub_download(REPO_ID, csv_name, repo_type="dataset", revision=listing["sha"],
                               local_dir=str(local_dir), token=token)
        st.update({"authorized": True, "reason": "ok", "csv_path": str(path)})
    except GatedRepoError as e:
        st["reason"] = f"GatedRepoError (HTTP 403): terms not accepted for this account/token. {str(e).splitlines()[0][:120]}"
    except (HfHubHTTPError, RepositoryNotFoundError) as e:
        st["reason"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
    return st


# ------------------------------------------------------------------ subset selection
def _norm(s) -> str:
    return str(s).strip().lower()


def select_pilot_subset(meta, sizes: dict[str, Optional[int]], *, per_cancer_organ: int = 6,
                        per_noncancer_organ: int = 3, max_noncancer_organs: int = 8,
                        max_total_bytes: int = 25 * 10**9, max_samples: int = 80) -> "tuple[list[str], dict]":
    """Pick human Visium (non-HD) samples. Pure function over the metadata dataframe.

    Rules: species == Homo sapiens; st_technology contains 'visium' and not 'hd'; for each organ
    (priority organs first) prefer cancer samples, distinct patients first (patient id taken from
    the metadata 'patient' column; missing -> 'unavailable' and treated as a unique group), then
    the highest ``spots_under_tissue``. Then up to ``per_noncancer_organ`` non-cancer samples for
    up to ``max_noncancer_organs`` organs. Stops at ``max_samples`` or ``max_total_bytes`` of h5ad.
    """
    import pandas as pd  # noqa: F401
    need = {"id", "species", "st_technology", "organ"}
    missing = need - set(meta.columns)
    if missing:
        raise KeyError(f"HEST metadata lacks required columns: {sorted(missing)}; have {list(meta.columns)}")
    df = meta.copy()
    for c in ("patient", "oncotree_code", "disease_state", "spots_under_tissue"):
        if c not in df.columns:
            df[c] = UNAVAILABLE
    df = df[df["species"].map(_norm).eq("homo sapiens")]
    tech = df["st_technology"].map(_norm)
    df = df[tech.str.contains("visium") & ~tech.str.contains("hd")]
    df["_spots"] = pd.to_numeric(df["spots_under_tissue"], errors="coerce").fillna(0)
    df["_cancer"] = df["disease_state"].map(_norm).eq("cancer") | df["oncotree_code"].map(
        lambda x: _norm(x) not in ("", "nan", "none", UNAVAILABLE))
    df["_patient"] = df["patient"].map(lambda x: UNAVAILABLE if str(x).strip().lower() in ("", "nan") else str(x))
    df["_organ"] = df["organ"].map(_norm)

    chosen: list[str] = []
    total = 0
    why: dict[str, str] = {}

    def take(sub, n, tag):
        nonlocal total
        seen_patients: set = set()
        sub = sub.sort_values("_spots", ascending=False)
        picked = []
        # pass 1 distinct known patients; pass 2 fill remaining
        for pass_ in (1, 2):
            for _, r in sub.iterrows():
                if len(picked) >= n or len(chosen) + len(picked) >= max_samples:
                    break
                sid = r["id"]
                if sid in chosen or sid in picked:
                    continue
                if pass_ == 1 and (r["_patient"] != UNAVAILABLE and r["_patient"] in seen_patients):
                    continue
                sz = sizes.get(f"st/{sid}.h5ad") or 0
                if total + sz > max_total_bytes:
                    continue
                picked.append(sid)
                seen_patients.add(r["_patient"])
                total += sz
                why[sid] = tag
        chosen.extend(picked)

    organs = sorted(df["_organ"].unique(), key=lambda o: (0 if any(k in o for k in PRIORITY_ORGANS) else 1, o))
    for o in organs:
        take(df[(df["_organ"] == o) & df["_cancer"]], per_cancer_organ, f"cancer:{o}")
    nc_organs = [o for o in organs if len(df[(df["_organ"] == o) & ~df["_cancer"]])][:max_noncancer_organs]
    for o in nc_organs:
        take(df[(df["_organ"] == o) & ~df["_cancer"]], per_noncancer_organ, f"noncancer:{o}")
    return chosen, {"why": why, "approx_h5ad_bytes": total}


# --------------------------------------------------------------------------- sync
def sync_hest(profile: str, p: dict, state: acq.StateStore, dry_run: bool = False) -> tuple[list[dict], dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    token = get_hf_token()
    listing = repo_listing(token)
    files = listing["files"]
    local = p["raw"] / "hest"
    local.mkdir(parents=True, exist_ok=True)

    census: dict = {}
    for f, sz in files.items():
        d = f.split("/")[0] if "/" in f else "(root)"
        c = census.setdefault(d, {"n_files": 0, "bytes": 0})
        c["n_files"] += 1
        c["bytes"] += sz or 0
    acq.write_provenance(p["meta"] / "hest_repo_census.json",
                         {"repo": REPO_ID, "revision": listing["sha"], "last_modified": listing["last_modified"],
                          "license": listing["license"], "gated": listing["gated"],
                          "n_files": len(files), "per_directory": census,
                          "metadata_csvs": sorted(f for f in files if METADATA_CSV_RE.match(f))})

    status = check_access(listing, local, token)
    acq.write_provenance(p["meta"] / "hest_access_status.json", status)
    info: dict = {"errors": [], "access": status, "revision": listing["sha"]}
    if not status["authorized"]:
        info["skipped"] = "HEST access denied; see docs/research/data_access_report.md"
        return [], info

    meta = pd.read_csv(status["csv_path"])
    info["metadata_columns"] = list(meta.columns)
    info["n_metadata_rows"] = int(len(meta))
    chosen, sel = select_pilot_subset(meta, files)
    info["selected_ids"] = chosen
    info["selection_info"] = sel
    if dry_run:
        return [], info
    need = sum(files.get(t.format(id=i)) or 0 for i in chosen for t in SAMPLE_FILE_TEMPLATES)
    ok, free = acq.check_disk_space(p["raw"], need)
    if not ok:
        info["errors"].append("insufficient disk space")
        return [], info

    rows: list[dict] = []
    for sid in chosen:
        for tmpl in SAMPLE_FILE_TEMPLATES:
            rel = tmpl.format(id=sid)
            if rel not in files:
                continue
            key = f"hest/{rel}"
            dest = local / rel
            ent = state.get(key)
            if dest.exists() and ent and ent["size"] == dest.stat().st_size == files[rel]:
                continue
            try:
                path = hf_hub_download(REPO_ID, rel, repo_type="dataset", revision=listing["sha"],
                                       local_dir=str(local), token=token)
                state.put(key, {"url": f"hf://datasets/{REPO_ID}/{rel}@{listing['sha']}",
                                "size": Path(path).stat().st_size, "sha256": acq.sha256_file(Path(path)),
                                "downloaded_at": acq.utc_now(), "role": tmpl.split("/")[0], "sample_id": sid,
                                "remote_size": files[rel]})
            except Exception as e:  # noqa: BLE001
                info["errors"].append(f"{rel}: {type(e).__name__}")

    from . import validation as val
    mi = meta.set_index("id")
    for sid in chosen:
        v = val.validate_hest_sample(local, sid)
        r = mi.loc[sid]
        h5key = f"hest/st/{sid}.h5ad"
        ent = state.get(h5key) or {}

        def g(col):
            x = r.get(col, UNAVAILABLE)
            return UNAVAILABLE if (x is None or str(x) == "nan") else str(x)
        rows.append({
            "dataset_name": HEST_DATASET, "accession": f"{REPO_ID}/{sid}",
            "source_url": f"https://huggingface.co/datasets/{REPO_ID}",
            "dataset_version": f"revision {listing['sha']}", "download_date": (ent.get("downloaded_at") or "")[:10] or UNAVAILABLE,
            "source_license": HEST_LICENSE, "redistributable": "false", "sample_id": sid,
            "patient_id": g("patient"), "cohort_id": g("dataset_title"),
            "tissue_type": g("organ"), "cancer_type": g("oncotree_code"),
            "platform": g("st_technology"), "assay": g("st_technology"), "sample_type": g("preservation"),
            "gene_count": v.get("n_genes", UNAVAILABLE), "spot_or_cell_count": v.get("n_spots", UNAVAILABLE),
            "has_histology": "true", "has_coordinates": "true" if v.get("has_spatial") else UNAVAILABLE,
            "has_raw_counts": "true" if v.get("integer_counts") else UNAVAILABLE,
            "has_clinical_outcomes": UNAVAILABLE, "technical_replicate_group": UNAVAILABLE,
            "local_path": str((local / "st" / f"{sid}.h5ad").relative_to(p["root"])),
            "sha256": ent.get("sha256", UNAVAILABLE),
            "preprocessing_status": "raw_downloaded_validated" if v.get("ok") else "raw_downloaded_validation_failed",
        })
    return rows, info

