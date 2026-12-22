"""Manifest helpers: merge per-dataset rows into data/metadata/dataset_manifest.csv."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .acquisition import MANIFEST_COLUMNS, read_manifest, write_manifest, normalise_row

__all__ = ["MANIFEST_COLUMNS", "merge_and_write", "check_manifest_contract"]


def merge_and_write(rows: Iterable[dict], path: Path, replace_datasets: Iterable[str] = ()) -> int:
    """Merge ``rows`` into an existing manifest.

    Existing rows whose ``dataset_name`` is in ``replace_datasets`` are dropped first, rows of
    other datasets are preserved. Returns total number of rows written.
    """
    path = Path(path)
    replace = set(replace_datasets)
    kept: list[dict] = []
    if path.exists():
        kept = [r for r in read_manifest(path) if r.get("dataset_name") not in replace]
    new = [normalise_row(r) for r in rows]
    return write_manifest(kept + new, path)


def check_manifest_contract(path: Path) -> list[str]:
    """Return a list of problems (empty if the manifest header is exactly MANIFEST_COLUMNS)."""
    import csv
    problems: list[str] = []
    with open(path, newline="") as fh:
        header = next(csv.reader(fh), [])
    if header != MANIFEST_COLUMNS:
        problems.append(f"header mismatch: {header}")
    return problems

