"""Patient-level validation splits and leakage audits.

Enforces two non-negotiable scientific rules:
1. Patients are the independent validation unit (technical replicates MUST stay in the same fold).
2. Feature normalization/selection occurs strictly inside each training partition.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PatientSplit:
    fold: int
    train_patients: list[str]
    val_patients: list[str]
    test_patients: list[str]
    train_samples: list[str]
    val_samples: list[str]
    test_samples: list[str]


def make_patient_splits(
    meta: pd.DataFrame,
    patient_col: str = "patient_id",
    sample_col: str = "sample_id",
    replicate_col: str | None = "technical_replicate_group",
    n_folds: int = 5,
    val_frac: float = 0.2,
    seed: int = 0,
    stratify_col: str | None = None,
) -> list[PatientSplit]:
    """Group-aware K-fold splits by patient (and replicate group if provided).

    Each patient appears in ``test_patients`` in exactly one fold. Validation patients are carved
    from the remaining training patients deterministically.
    """
    df = meta.copy()
    if replicate_col and replicate_col in df.columns:
        # Ensure any samples sharing a replicate group are forced into the same super-group
        groups = df[replicate_col].fillna(df[patient_col]).astype(str)
        df["_group"] = groups
    else:
        df["_group"] = df[patient_col].astype(str)
    # Check consistency: one patient must map to one group
    pg = df.groupby(patient_col)["_group"].nunique()
    if (pg > 1).any():
        raise ValueError(f"Patient maps to multiple replicate groups: {pg[pg > 1].index.tolist()}")
    uniq_p = np.array(sorted(df["_group"].unique()))
    if n_folds > len(uniq_p):
        n_folds = len(uniq_p)
    rng = np.random.default_rng(seed)
    if stratify_col and stratify_col in df.columns:
        # simple round-robin stratified assignment
        p_label = df.groupby("_group")[stratify_col].first().fillna("NA").astype(str)
        fold_map = {}
        fi = 0
        for lbl in sorted(p_label.unique()):
            ps = np.array(sorted(p_label[p_label == lbl].index))
            rng.shuffle(ps)
            for p in ps:
                fold_map[p] = fi % n_folds
                fi += 1
        fold_assign = np.array([fold_map[p] for p in uniq_p])
    else:
        perm = rng.permutation(len(uniq_p))
        fold_assign = np.empty(len(uniq_p), dtype=int)
        fold_assign[perm] = np.arange(len(uniq_p)) % n_folds

    splits = []
    for k in range(n_folds):
        te_g = sorted(uniq_p[fold_assign == k].tolist())
        rest = sorted(uniq_p[fold_assign != k].tolist())
        rng_k = np.random.default_rng(seed + 100 + k)
        rest_perm = list(rest)
        rng_k.shuffle(rest_perm)
        n_val = max(1, int(round(val_frac * len(rest_perm)))) if len(rest_perm) >= 3 else 0
        va_g = sorted(rest_perm[:n_val])
        tr_g = sorted(rest_perm[n_val:])
        tr_m = df["_group"].isin(tr_g)
        va_m = df["_group"].isin(va_g)
        te_m = df["_group"].isin(te_g)
        sp = PatientSplit(
            fold=k,
            train_patients=sorted(df.loc[tr_m, patient_col].astype(str).unique().tolist()),
            val_patients=sorted(df.loc[va_m, patient_col].astype(str).unique().tolist()),
            test_patients=sorted(df.loc[te_m, patient_col].astype(str).unique().tolist()),
            train_samples=sorted(df.loc[tr_m, sample_col].astype(str).unique().tolist()),
            val_samples=sorted(df.loc[va_m, sample_col].astype(str).unique().tolist()),
            test_samples=sorted(df.loc[te_m, sample_col].astype(str).unique().tolist()),
        )
        assert_no_leakage(sp, df, patient_col, sample_col, replicate_col)
        splits.append(sp)
    return splits


def assert_no_leakage(
    sp: PatientSplit,
    meta: pd.DataFrame,
    patient_col: str = "patient_id",
    sample_col: str = "sample_id",
    replicate_col: str | None = "technical_replicate_group",
) -> None:
    """Assert zero patient, sample, or technical-replicate overlap across train/val/test."""
    tp, vp, ep = set(sp.train_patients), set(sp.val_patients), set(sp.test_patients)
    assert not (tp & vp), f"train/val patient overlap: {tp & vp}"
    assert not (tp & ep), f"train/test patient overlap: {tp & ep}"
    assert not (vp & ep), f"val/test patient overlap: {vp & ep}"
    ts, vs, es = set(sp.train_samples), set(sp.val_samples), set(sp.test_samples)
    assert not (ts & vs) and not (ts & es) and not (vs & es), "sample overlap across partitions"
    if replicate_col and replicate_col in meta.columns:
        sub = meta.set_index(sample_col)[replicate_col].dropna().astype(str).to_dict()
        rg_tr = {sub[s] for s in ts if s in sub}
        rg_va = {sub[s] for s in vs if s in sub}
        rg_te = {sub[s] for s in es if s in sub}
        assert not (rg_tr & rg_va) and not (rg_tr & rg_te) and not (rg_va & rg_te), "replicate group leaked across folds"

