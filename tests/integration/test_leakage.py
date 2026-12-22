"""Automated data-leakage audit tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hibso.evaluation.generalization import assert_no_leakage, make_patient_splits
from hibso.evaluation.spatial import blocked_holdout


def test_patient_splits_group_replicates_strictly():
    rows = []
    for p in range(10):
        n_rep = 2 if p % 2 == 0 else 1
        for r in range(n_rep):
            rows.append(dict(sample_id=f"S{p}_{r}", patient_id=f"P{p}", technical_replicate_group=f"P{p}", site="Oropharynx"))
    meta = pd.DataFrame(rows)
    splits = make_patient_splits(meta, n_folds=5, seed=0, stratify_col="site")
    seen_test = set()
    for sp in splits:
        assert_no_leakage(sp, meta)
        assert not (seen_test & set(sp.test_patients))
        seen_test.update(sp.test_patients)
        # Every replicate of a test patient must be in test_samples
        for p in sp.test_patients:
            all_s = set(meta.loc[meta["patient_id"] == p, "sample_id"])
            assert all_s.issubset(set(sp.test_samples))
    assert seen_test == set(meta["patient_id"])


def test_spatial_holdout_buffer_prevents_neighborhood_leakage():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (1000, 2))
    buf = 0.05
    tr, te, bf = blocked_holdout(X, holdout_frac=0.2, n_blocks=20, seed=0, buffer=buf)
    assert len(set(tr) & set(te)) == 0
    assert len(set(tr) & set(bf)) == 0
    assert len(set(te) & set(bf)) == 0
    from scipy.spatial import cKDTree
    d = cKDTree(X[te]).query(X[tr])[0]
    assert np.all(d >= buf - 1e-12)


def test_real_gse300147_manifest_has_no_replicate_leakage():
    from pathlib import Path
    p = Path("data/metadata/gse300147_samples.csv")
    if not p.exists():
        pytest.skip("gse300147_samples.csv not present")
    meta = pd.read_csv(p)
    hnscc = meta[meta["geo_cohort_note"] == "HNSCC"].reset_index(drop=True)
    splits = make_patient_splits(hnscc, n_folds=5, seed=42, stratify_col="p16_status")
    assert len(splits) == 5
    for sp in splits:
        assert_no_leakage(sp, hnscc)

