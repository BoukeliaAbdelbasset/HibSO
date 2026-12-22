#!/usr/bin/env python3
"""Download and SHA256-verify the 13 publicly redistributable external benchmark files.

Covers:
  - Type 3a: 10x Visium BRCA1 (V1_Breast_Cancer_Block_A_Section_1 + SEDR annotations)
  - Type 3b: 10x Xenium BRCA Rep1 (Janesick et al., Nat. Commun. 2023)
  - Type 3c: Nuclear-segmented 10x Visium HD CRC P2 (Zenodo 10.5281/zenodo.11402686, CC0)

Note: No non-redistributable internal kidney files are downloaded or referenced here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import urllib.request
from pathlib import Path

MANIFEST_DEFAULT = Path(__file__).resolve().parents[1] / "manifests" / "external_validation_manifest.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Download and SHA256-verify external public HiBSO datasets.")
    ap.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT)
    ap.add_argument("--out", type=Path, default=Path("data/raw/external"))
    ap.add_argument("--verify-only", action="store_true", help="Only verify already-downloaded files.")
    args = ap.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    with args.manifest.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    ok = 0
    for r in rows:
        cohort = r["cohort"]
        fname = r["filename"]
        expected = r["sha256"].strip().lower()
        url = r["url"].strip()
        dest = args.out / cohort / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            if args.verify_only:
                print(f"[MISS] {dest}")
                continue
            print(f"[GET ] {cohort}/{fname} ...", flush=True)
            urllib.request.urlretrieve(url, dest)
        actual = sha256_file(dest)
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {dest}: expected {expected}, got {actual}")
        print(f"[OK  ] {cohort}/{fname} ({actual[:12]})")
        ok += 1

    print(f"Verified {ok}/{len(rows)} files against {args.manifest}")
    print("Upstream cohort pointers:")
    print("  - HEST-1k: https://huggingface.co/datasets/MahmoodLab/hest (requires HF access)")
    print("  - GSE300147 (HNSCC Xenium): https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE300147")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

