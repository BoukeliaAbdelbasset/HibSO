"""Reusable, resumable data-acquisition manager and CLI-facing entry points.

Public API (consumed by ``dasso data list|sync|validate``)::

    list_datasets() -> list[dict]
    sync(profile: str, root: Path) -> dict
    validate(root: Path) -> dict

``root`` is the *project root* (the directory that contains ``data/``). All
downloads go to ``<root>/data/raw/<dataset>/...`` (gitignored) and all
metadata/provenance to ``<root>/data/metadata/``.

Design rules (scientific hygiene):
  * Nothing is fabricated. Missing facts are written literally as ``"unavailable"``.
  * Tokens are never logged or written to disk by this package.
  * Access gates are never bypassed: an HTTP 401/403 or a HuggingFace gated-repo
    error is recorded and the corresponding dataset is skipped.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import logging
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Iterable, Optional

import requests

log = logging.getLogger("hibso.data")

UNAVAILABLE = "unavailable"

MANIFEST_COLUMNS = [
    "dataset_name", "accession", "source_url", "dataset_version", "download_date",
    "source_license", "redistributable", "sample_id", "patient_id", "cohort_id",
    "tissue_type", "cancer_type", "platform", "assay", "sample_type", "gene_count",
    "spot_or_cell_count", "has_histology", "has_coordinates", "has_raw_counts",
    "has_clinical_outcomes", "technical_replicate_group", "local_path", "sha256",
    "preprocessing_status",
]

PROFILES = ("smoke", "pilot", "full")
USER_AGENT = "dasso-data-manager/0.1 (research; contact: repository owner)"


# --------------------------------------------------------------------------- utils
def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def today() -> str:
    return _dt.datetime.now(_dt.timezone.utc).date().isoformat()


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000.0:
            return f"{n:.1f} {unit}"
        n /= 1000.0
    return f"{n:.1f} PB"


def check_disk_space(path: Path, required_bytes: int, safety_margin: int = 5 * 10**9) -> tuple[bool, int]:
    """Return ``(ok, free_bytes)``; ok iff free >= required + safety margin."""
    path = Path(path)
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    return free >= required_bytes + safety_margin, free


def check_connectivity(url: str = "https://ftp.ncbi.nlm.nih.gov/geo/", timeout: float = 15.0) -> bool:
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True, headers={"User-Agent": USER_AGENT})
        return r.status_code < 500
    except requests.RequestException:
        return False


def geo_ftp_to_https(url: str) -> str:
    """GEO SOFT lists ``ftp://ftp.ncbi.nlm.nih.gov/...``; the same tree is served over HTTPS."""
    if url.startswith("ftp://"):
        return "https://" + url[len("ftp://"):]
    return url


# ------------------------------------------------------------------- state store
class StateStore:
    """Thread-safe JSON store recording completed downloads (size, sha256, url, time)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict = {"version": 1, "files": {}}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except json.JSONDecodeError:
                log.warning("state file %s is corrupt; starting fresh (files will be re-verified)", self.path)
        self._data.setdefault("files", {})

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            v = self._data["files"].get(key)
            return dict(v) if v else None

    def put(self, key: str, entry: dict) -> None:
        with self._lock:
            self._data["files"][key] = entry
            self._flush_locked()

    def remove(self, key: str) -> None:
        with self._lock:
            self._data["files"].pop(key, None)
            self._flush_locked()

    def items(self) -> dict:
        with self._lock:
            return {k: dict(v) for k, v in self._data["files"].items()}

    def _flush_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._data, indent=1, sort_keys=True))
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------- download
@dataclass
class FileTask:
    url: str
    dest: Path                       # absolute path
    key: str                         # state key (path relative to raw root)
    expected_size: Optional[int] = None
    expected_sha256: Optional[str] = None
    role: str = ""
    sample_id: str = ""


@dataclass
class DownloadResult:
    key: str
    path: str
    url: str
    status: str                      # downloaded | skipped_complete | resumed | failed | denied
    size: int = 0
    sha256: str = ""
    error: str = ""
    downloaded_at: str = ""


class DownloadError(RuntimeError):
    pass


class AccessDenied(DownloadError):
    pass


def remote_size(url: str, session: Optional[requests.Session] = None, timeout: float = 60.0) -> Optional[int]:
    """Content-Length by HTTP HEAD (None if the server does not provide it)."""
    s = session or requests
    r = s.head(url, allow_redirects=True, timeout=timeout, headers={"User-Agent": USER_AGENT})
    if r.status_code in (401, 403):
        raise AccessDenied(f"HTTP {r.status_code} for {url}")
    r.raise_for_status()
    cl = r.headers.get("content-length")
    return int(cl) if cl is not None else None


def _hash_prefix(path: Path, h: "hashlib._Hash", chunk: int = 8 * 1024 * 1024) -> None:
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)


def is_complete(task: FileTask, state: StateStore, verify_hash: bool = False) -> bool:
    """A file is complete iff it exists, its size matches the state record (and expected size
    when known), no ``.part`` file lingers, and (optionally) its sha256 matches."""
    dest = Path(task.dest)
    if not dest.exists():
        return False
    ent = state.get(task.key)
    if not ent:
        return False
    size = dest.stat().st_size
    if size != ent.get("size"):
        return False
    if task.expected_size is not None and size != task.expected_size:
        return False
    if verify_hash:
        sh = sha256_file(dest)
        if sh != ent.get("sha256"):
            return False
        if task.expected_sha256 and sh != task.expected_sha256:
            return False
    return True


def find_incomplete(raw_root: Path, state: StateStore) -> list[dict]:
    """List ``*.part`` files and state entries whose file is missing or has a different size."""
    out: list[dict] = []
    raw_root = Path(raw_root)
    if raw_root.exists():
        for p in raw_root.rglob("*.part"):
            out.append({"path": str(p), "reason": "partial_download", "size": p.stat().st_size})
    for key, ent in state.items().items():
        p = raw_root / key
        if not p.exists():
            out.append({"path": str(p), "reason": "missing_but_in_state"})
        elif p.stat().st_size != ent.get("size"):
            out.append({"path": str(p), "reason": "size_mismatch",
                        "expected": ent.get("size"), "actual": p.stat().st_size})
    return out


def download_file(
    task: FileTask,
    state: StateStore,
    session: Optional[requests.Session] = None,
    max_retries: int = 6,
    chunk: int = 1024 * 1024,
    timeout: float = 60.0,
    verify_existing_hash: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> DownloadResult:
    """Resumable HTTP(S) download to ``task.dest`` via a ``.part`` file and HTTP ``Range``.

    * already-complete files (per ``state``) are skipped;
    * a partial ``.part`` file is resumed with ``Range: bytes=<n>-``; if the server ignores
      Range (HTTP 200) the file is restarted from scratch;
    * the sha256 is computed over the whole final file and stored in ``state``;
    * the final rename is atomic; size is checked against Content-Length / ``expected_size``.
    """
    sess = session or requests.Session()
    dest = Path(task.dest)
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if is_complete(task, state, verify_hash=verify_existing_hash):
        ent = state.get(task.key) or {}
        return DownloadResult(task.key, str(dest), task.url, "skipped_complete",
                              size=ent.get("size", 0), sha256=ent.get("sha256", ""),
                              downloaded_at=ent.get("downloaded_at", ""))
    if dest.exists():          # present but not trusted by state -> re-verify against remote size
        log.info("existing %s not in state / mismatched; re-downloading", dest.name)
        dest.unlink()

    resumed = False
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            total = task.expected_size
            if total is None:
                total = remote_size(task.url, sess, timeout)
            have = part.stat().st_size if part.exists() else 0
            if total is not None and have > total:
                part.unlink()
                have = 0
            headers = {"User-Agent": USER_AGENT}
            if have > 0:
                headers["Range"] = f"bytes={have}-"
            if total is not None and have == total:
                pass  # fully downloaded .part; just finalise
            else:
                r = sess.get(task.url, headers=headers, stream=True, timeout=timeout)
                if r.status_code in (401, 403):
                    raise AccessDenied(f"HTTP {r.status_code} for {task.url}")
                if r.status_code == 416:         # range not satisfiable -> restart cleanly
                    part.unlink(missing_ok=True)
                    have = 0
                    r.close()
                    raise DownloadError("HTTP 416 (restarting)")
                r.raise_for_status()
                if have > 0 and r.status_code == 200:
                    log.info("server ignored Range for %s; restarting from byte 0", dest.name)
                    have = 0
                    part.unlink(missing_ok=True)
                elif have > 0:
                    resumed = True
                mode = "ab" if have > 0 else "wb"
                with open(part, mode) as fh:
                    for blk in r.iter_content(chunk_size=chunk):
                        if blk:
                            fh.write(blk)
                r.close()
            size = part.stat().st_size
            if total is not None and size != total:
                raise DownloadError(f"size mismatch after transfer: got {size}, expected {total}")
            sh = sha256_file(part)
            if task.expected_sha256 and sh != task.expected_sha256:
                part.unlink(missing_ok=True)
                raise DownloadError("sha256 mismatch against expected value; partial removed")
            os.replace(part, dest)
            ts = utc_now()
            state.put(task.key, {"url": task.url, "size": size, "sha256": sh,
                                 "downloaded_at": ts, "role": task.role, "sample_id": task.sample_id,
                                 "remote_size": total})
            return DownloadResult(task.key, str(dest), task.url, "resumed" if resumed else "downloaded",
                                  size=size, sha256=sh, downloaded_at=ts)
        except AccessDenied as e:
            return DownloadResult(task.key, str(dest), task.url, "denied", error=str(e))
        except (requests.RequestException, DownloadError, OSError) as e:
            last_err = f"{type(e).__name__}: {e}"
            log.warning("attempt %d/%d failed for %s: %s", attempt, max_retries, dest.name, last_err)
            sleep(min(60.0, 2.0 ** attempt))
    return DownloadResult(task.key, str(dest), task.url, "failed", error=last_err)


def download_many(tasks: Iterable[FileTask], state: StateStore, workers: int = 3,
                  **kw) -> list[DownloadResult]:
    tasks = list(tasks)
    sess = requests.Session()
    results: list[DownloadResult] = []

    def _one(t: FileTask) -> DownloadResult:
        res = download_file(t, state, session=sess, **kw)
        log.info("%-17s %s (%s)", res.status, t.key, human_bytes(res.size) if res.size else res.error)
        return res

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for r in ex.map(_one, tasks):
            results.append(r)
    return results


# --------------------------------------------------------------------- manifest
def normalise_row(row: dict) -> dict:
    out = {}
    for c in MANIFEST_COLUMNS:
        v = row.get(c, UNAVAILABLE)
        if v is None or v == "":
            v = UNAVAILABLE
        if isinstance(v, bool):
            v = "true" if v else "false"
        out[c] = v
    extra = set(row) - set(MANIFEST_COLUMNS)
    if extra:
        raise ValueError(f"unknown manifest columns: {sorted(extra)}")
    return out


def write_manifest(rows: Iterable[dict], path: Path) -> int:
    """Write the manifest with EXACTLY ``MANIFEST_COLUMNS``. Returns number of rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [normalise_row(r) for r in rows]
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return len(rows)


def read_manifest(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_provenance(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload.setdefault("written_at", utc_now())
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))


# ---------------------------------------------------------------- dataset registry
@dataclass
class DatasetInfo:
    name: str
    accession: str
    description: str
    license: str
    redistributable: str
    profiles: tuple
    notes: str = ""


REGISTRY: list[DatasetInfo] = [
    DatasetInfo(
        name="GSE300147_xenium_hnscc", accession="GSE300147",
        description="Xenium V1 (477-gene) fresh-frozen HNSCC (10 patients, 17 sections) + 1 ameloblastoma; Baylor/Hudson lab",
        license="unverified (GEO states no explicit license; GEO terms apply)", redistributable="false",
        profiles=("smoke", "pilot", "full"),
        notes="smoke = 2 samples (GSM9054471, GSM9054488 by default selection rule: first HNSCC + ameloblastoma)"),
    DatasetInfo(
        name="HEST-1k", accession="MahmoodLab/hest",
        description="HEST-1k spatial transcriptomics + histology (HuggingFace, gated 'auto')",
        license="CC BY-NC-SA 4.0 (gated; terms acceptance required)", redistributable="false",
        profiles=("pilot", "full"),
        notes="requires HF_TOKEN (or huggingface_hub login) of an account that accepted the terms"),
    DatasetInfo(
        name="GSE243280_janesick_breast_paired", accession="GSE243275+GSE243168",
        description="FFPE breast cancer: Xenium (GSE243168) + Visium CytAssist (GSE243275), serial sections of same block (Janesick 2023)",
        license="unverified (GEO states no explicit license)", redistributable="false",
        profiles=("full",),
        notes="~9.9 GB (Xenium Rep1 outs.zip dominates)"),
]


def list_datasets() -> list[dict]:
    """Describe registered datasets and their profile membership (no network)."""
    return [dict(asdict(d), profiles=list(d.profiles)) for d in REGISTRY]


def _paths(root: Path) -> dict:
    root = Path(root)
    return {
        "root": root,
        "raw": root / "data" / "raw",
        "meta": root / "data" / "metadata",
        "logs": root / "results" / "logs",
        "state": root / "data" / "metadata" / "download_state.json",
        "manifest": root / "data" / "metadata" / "dataset_manifest.csv",
    }


def sync(profile: str, root: Path, workers: int = 3, dry_run: bool = False,
         include_hest: bool = True) -> dict:
    """Download/refresh the datasets of ``profile`` ('smoke' | 'pilot' | 'full') under ``root``.

    Idempotent and resumable. Returns a summary dict (also written to
    ``data/metadata/sync_summary_<profile>.json``). Never raises for per-dataset failures:
    failures are recorded under ``summary['datasets'][name]['errors']``.
    """
    from . import geo as _geo, hest as _hest, tenx as _tenx, manifest as _manifest  # local import (cycles)

    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {PROFILES}")
    p = _paths(root)
    for k in ("raw", "meta", "logs"):
        p[k].mkdir(parents=True, exist_ok=True)
    state = StateStore(p["state"])
    summary: dict = {"profile": profile, "started_at": utc_now(), "root": str(p["root"]), "datasets": {}}

    if not check_connectivity():
        summary["error"] = "no connectivity to ftp.ncbi.nlm.nih.gov"
        log.error(summary["error"])
        return summary

    manifest_rows: list[dict] = []

    # ---- GEO GSE300147
    ds = {"errors": []}
    summary["datasets"]["GSE300147_xenium_hnscc"] = ds
    try:
        rows, info = _geo.sync_gse300147(profile, p, state, workers=workers, dry_run=dry_run)
        manifest_rows += rows
        ds.update(info)
    except Exception as e:  # noqa: BLE001 - record and continue
        log.exception("GSE300147 failed")
        ds["errors"].append(f"{type(e).__name__}: {e}")

    # ---- HEST
    if profile in ("pilot", "full") and include_hest:
        hs = {"errors": []}
        summary["datasets"]["HEST-1k"] = hs
        try:
            rows, info = _hest.sync_hest(profile, p, state, dry_run=dry_run)
            manifest_rows += rows
            hs.update(info)
        except Exception as e:  # noqa: BLE001
            log.exception("HEST failed")
            hs["errors"].append(f"{type(e).__name__}: {e}")

    # ---- extras
    if profile == "full":
        xs = {"errors": []}
        summary["datasets"]["GSE243280_janesick_breast_paired"] = xs
        try:
            rows, info = _tenx.sync_janesick(p, state, workers=workers, dry_run=dry_run)
            manifest_rows += rows
            xs.update(info)
        except Exception as e:  # noqa: BLE001
            log.exception("Janesick paired breast failed")
            xs["errors"].append(f"{type(e).__name__}: {e}")

    if not dry_run:
        _manifest.merge_and_write(manifest_rows, p["manifest"], replace_datasets=[
            r["dataset_name"] for r in manifest_rows])
        _tenx.write_investigation_table(p["meta"] / "additional_datasets_investigation.csv")
    summary["finished_at"] = utc_now()
    summary["incomplete"] = find_incomplete(p["raw"], state)
    if not dry_run:
        write_provenance(p["meta"] / f"sync_summary_{profile}.json", summary)
    return summary


def validate(root: Path) -> dict:
    """Validate everything present under ``root``: state/size consistency, partial files,
    Xenium h5/parquet integrity & gene-panel/cell-count checks, manifest column contract,
    and HEST h5ad files if present. Returns a report dict (``ok`` key summarises)."""
    from . import validation as _val
    return _val.validate_all(Path(root))

