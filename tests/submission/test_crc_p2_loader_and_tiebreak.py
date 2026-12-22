"""Unit tests for randomized tie-breaking exchangeability and Visium HD CRC P2 loader."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hibso.gcie.cluster_inference import standardize_obs_and_loo


def test_randomized_tie_breaking_uniform_under_exact_ties() -> None:
    """Under 100% tied values, randomized permutation tie-breaking must stay exchangeable."""
    B = 49
    ne = 80
    J_obs = np.zeros(ne, dtype=np.float64)
    J_null = np.zeros((B, ne), dtype=np.float64)

    obs_means = []
    for seed in range(30):
        z_obs, z_null = standardize_obs_and_loo(J_obs, J_null, mode="normal_scores", seed=seed)
        assert z_obs.shape == (ne,)
        assert z_null.shape == (B, ne)
        assert np.all(np.isfinite(z_obs)) and np.all(np.isfinite(z_null))
        # Every column must contain the exact same multiset of Blom scores
        all_z = np.vstack([z_obs[None, :], z_null])
        assert np.allclose(all_z.mean(axis=0), 0.0, atol=1e-12)
        obs_means.append(float(z_obs.mean()))

    # Under exact exchangeability, E[mean(z_obs)] = 0 and |mean across 30 seeds| is tiny
    assert abs(np.mean(obs_means)) < 0.08
    # Different seeds produce different tie breaks
    z0, _ = standardize_obs_and_loo(J_obs, J_null, mode="normal_scores", seed=0)
    z1, _ = standardize_obs_and_loo(J_obs, J_null, mode="normal_scores", seed=1)
    assert not np.allclose(z0, z1)


def test_crc_p2_metadata_alignment() -> None:
    crc_dir = ROOT / "data/raw/external_colorectal/segmented_nuclei/output"
    if not (crc_dir / "coordinates.tsv").exists():
        pytest.skip("CRC P2 external dataset not present locally")
    from run_external_crc_validation import load_crc_p2_metadata, select_interface_fovs

    meta, feats = load_crc_p2_metadata(crc_dir)
    assert len(meta) == 305590
    assert int(meta["selected"].sum()) == 248803
    assert set(meta["label_major"].unique()) == {
        "Neoplasm",
        "Non-neoplastic Epithelium",
        "Connective Tissue",
        "Smooth Muscle",
    }
    fovs = select_interface_fovs(meta, n_fovs=8)
    assert len(fovs) == 8
    # Ensure disjoint tiles (no overlapping original row IDs)
    seen = set()
    for fv in fovs:
        s = set(int(r) for r in fv["orig_rows"])
        assert len(seen & s) == 0
        seen |= s

