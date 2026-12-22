#!/usr/bin/env python3
"""Programmatic verification of ready_HiBSO manuscript claims, bibliography,
SHA256 manifests, taxonomy, reconciliation, and word counts.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def _check(label: str, text: str, needle: str, errs: list[str]) -> None:
    if needle not in text:
        errs.append(f"[MISSING] {label}: expected `{needle}`")


def _clean_tex(s: str) -> str:
    s = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", " ", s, flags=re.S)
    s = re.sub(r"\\cite\{[^}]*\}", "", s)
    s = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = re.sub(r"[\${}~&]", " ", s).replace("--", " ")
    return s


def main() -> int:
    code_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", type=Path, default=code_root.parent / "latex")
    ap.add_argument("--registry", type=Path, default=code_root / "results_registry" / "metrics_registry.json")
    ap.add_argument("--manifest", type=Path, default=code_root / "manifests" / "external_validation_manifest.csv")
    args = ap.parse_args()

    main_t = (args.latex / "main.tex").read_text(encoding="utf-8")
    supp_t = (args.latex / "supplementary.tex").read_text(encoding="utf-8")
    cov_t = (args.latex / "cover_letter.tex").read_text(encoding="utf-8")
    bib_t = (args.latex / "references.bib").read_text(encoding="utf-8")
    reg = json.loads(args.registry.read_text(encoding="utf-8"))
    man = pd.read_csv(args.manifest)

    errs: list[str] = []

    # 1. Word counts
    ma = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_t, re.S)
    if not ma:
        errs.append("[MISSING] Abstract block")
    else:
        ac = _clean_tex(ma.group(1))
        ws_abs = len([w for w in ac.split() if w])
        al_abs = len(re.findall(r"[A-Za-z0-9]+", ac))
        print(f"[INFO] Abstract: {ws_abs} WS words (<=140) | {al_abs} alnum tokens (<=148)")
        if ws_abs > 140:
            errs.append(f"[FAIL] Abstract WS {ws_abs} > 140")
        if al_abs > 148:
            errs.append(f"[FAIL] Abstract alnum {al_abs} > 148")

    mm = re.search(r"\\section\*\{Introduction\}(.*?)\\section\*\{Methods\}", main_t, re.S)
    if not mm:
        errs.append("[MISSING] Intro..Discussion block")
    else:
        ws_mt = len([w for w in _clean_tex(mm.group(1)).split() if w])
        print(f"[INFO] Main text (Intro+Results+Discussion): {ws_mt} WS words (<=3500)")
        if ws_mt > 3500:
            errs.append(f"[FAIL] Main text WS {ws_mt} > 3500")

    # 2. Bibliography primary-record checks
    for needle, desc in [
        ("Kiessling, Paul", "Paul Kiessling"),
        ("Dong, Suyu and Wang, Guohua and Zhao, Yuming", "6-author Bell 2026"),
        ("pages     = {35--45}", "MICCAI 2026 pp 35-45"),
        ("10.64898/2026.03.12.711362", "UniST bioRxiv DOI"),
        ("eaec3133", "McCord 2026 Sci Immunol"),
        ("10.1038/s43588-026-01020-x", "DISSECT Nat Comput Sci 2026"),
        ("10.1038/s41592-025-02899-6", "Novae Nat Methods 2025"),
        ("Jiang, Hanyang", "Hanyang Jiang ICML 2026"),
    ]:
        _check(f"references.bib ({desc})", bib_t, needle, errs)
    for bad in ("Kiessling, Peter", "Jiang, Hao"):
        if bad in bib_t:
            errs.append(f"[FAIL] Forbidden stale author `{bad}` in references.bib")

    # 3. Taxonomy, author, placeholder checks
    for name, txt in [("main.tex", main_t), ("supp.tex", supp_t), ("cover_letter.tex", cov_t)]:
        for bad in ("HiBSO Research Team", "XXXXXXX"):
            if bad in txt:
                errs.append(f"[FAIL] Placeholder `{bad}` in {name}")
    for tok in ("Type~3a", "Type~3b", "Type~3c", "Abdelbasset Boukelia", "he2026dissect", "blampey2025novae", "approximate parametric-bootstrap calibration"):
        _check("main.tex", main_t, tok, errs)
    for tok in ("120 downloaded", "118 QC-accounted", "89 loaded", "Min--max", "0.945", "0.9145", "0.006"):
        _check("supplementary.tex", supp_t, tok, errs)

    # 4. All 13 SHA256 prefixes in Table S14 match external_validation_manifest.csv
    if len(man) != 13:
        errs.append(f"[FAIL] Expected 13 rows in manifest, got {len(man)}")
    for _, r in man.iterrows():
        pref = str(r["sha256"]).lower()[:12]
        _check(f"Table S14 SHA256 ({r['filename']})", supp_t, f"\\texttt{{{pref}}}", errs)

    # 5. Table S1..S19 parity & Table S9 == Table S13 (4 pathways Sig. cl.)
    supp_labels = re.findall(r"\\label\{tab:s(\d+)\}", supp_t)
    if supp_labels != [str(i) for i in range(1, 27)]:
        errs.append(f"[FAIL] Supplementary table labels mismatch: {supp_labels}")
    for tok in ("0.945 & 0.36 & $+0.0005$", "0.961 & 0.64 & $-0.0061$", "0.960 & 0.80 & $+0.0027$"):
        _check("Table S13 (4 pw)", supp_t, tok, errs)
    for tok in ("$0.36\\pm 0.58$", "$0.64\\pm 1.50$", "$0.80\\pm 0.92$"):
        _check("Table S9 (4 pw)", supp_t, tok, errs)

    # 6. Public/internal separation inside metrics_registry.json
    pub_str = json.dumps(reg.get("public_cohorts", {}))
    leaks = sum(1 for k in range(1, 25) if f"INT{k}" in pub_str)
    if leaks:
        errs.append(f"[FAIL] Found {leaks} INT1-24 leaks inside public_cohorts")

    if errs:
        print(f"VERIFY FACTS: FAIL ({len(errs)} issue(s))")
        for e in errs:
            print(" ", e)
        return 1
    print(f"VERIFY FACTS: PASS (0 mismatches; {len(supp_labels)} supp tables; 13/13 SHA256 prefixes; 0 INT leaks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

