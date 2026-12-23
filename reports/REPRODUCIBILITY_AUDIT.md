# Reproducibility Audit — HiBSO Master Revision

**Revision Branch:** `revision/ncs-methodological-strengthening`  
**Base Commit:** `5b18f8a`  
**Hardware:** 28-core `x86_64` CPU, 125 GiB RAM (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`)  
**Software (active `.venv`):** NumPy `2.2.6`, SciPy `1.15.3`, scikit-learn `1.6.1`, PyTorch `2.12.1+cu130` (pinned release spec in `ready_HiBSO/code/environment.yml`).

## 1. Data Provenance & Governance
- **Public primary cohorts (43 verified donor-grouped slides):** HEST-1k public Visium cancer ($n=22$), HEST Xenium cancer ($n=11$), GEO `GSE300147` HNSCC ($n=10$ donors across 17 sections).
- **Public calibration cohort:** HEST healthy Visium ($n=16$).
- **External boundary validation (13 SHA256-verified public files in `manifests/external_validation_manifest.csv`):**
  - Type 3a (manual H&E, SEDR): 10x Visium BRCA1 (`V1_Breast_Cancer_Block_A_Section_1`).
  - Type 3b (expression-derived compartments): 10x Xenium BRCA Rep1.
  - Type 3c (pathologist-assisted, H&E + marker-informed): 10x Visium HD CRC P2 (CC0, Zenodo `10.5281/zenodo.11402686`).
- **Non-redistributable internal cohort:** Internal kidney (`INT1–24`, Meylan et al. 2022) is **strictly excluded** from `ready_HiBSO/code/` and public headline metrics.

## 2. Automated Verification Gates
- `ready_HiBSO/code/scripts/verify_facts.py`: **PASS** (0 mismatches, 19/19 supp tables, 13/13 SHA256 prefixes, 0 INT leaks).
- `scripts/audit_submission_hygiene.py`: **PASS** (0 forbidden strings across `.tex` and `.pdf`).
- `audit_scientific_code.py`: **PASS** (`CRITICAL=0 | HIGH=0 | MEDIUM=0` on `hibso/` 91 files and all new revision scripts).
- `pytest tests/` in `ready_HiBSO/code/`: **116 passed, 2 skipped, 0 failed**.
- `scripts/run_smoke_test.py`: **PASS** (`0.74 s`).

## 3. Not Run / Blocked Items (Transparently Documented)
- **BayesSpace:** Blocked under R 4.3.3 / Bioconductor 3.18 (`rsvd` unavailable).
- **StarTrail, SpaSEG, DiST:** Not executed locally in this environment; classified in `reports/SOTA_LITERATURE_AUDIT.md` without fabricated benchmark numbers.
- **Full `B=999` across all 12 null regimes × `R=500`:** Computationally heavy; staged revision protocol ran `B=499` on the anti-conservative `anisotropic_gp` regime (`R=50`) plus `R=500, B=199` on `anisotropic_gp` and `uneven_density`.

