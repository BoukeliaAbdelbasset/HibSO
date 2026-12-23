# Master Research Revision Changelog — HiBSO

- **Original commit:** `5b18f8a` (`main`)
- **Revision branch:** `revision/ncs-methodological-strengthening`
- **Date:** December 22, 2026

| Component | Original Status | Modification | New Experiment | Verified Outcome |
|---|---|---|---|---|
| **SOTA Literature** | Missing StarTrail, DiST, SpaSEG, NAR 2025, GB 2026 | Verified DOIs/records; added 4-group task-aware audit & bib entries | Live literature search | `reports/SOTA_LITERATURE_AUDIT.md` + updated `references.bib` |
| **Anisotropic GP Calibration (M3)** | `0.074 [0.053, 0.101]` at `R=500, B=199` | Tested `B=499`, `n_rff=480`, `cluster_size` vs `excess_sum` | `aniso_calibration_audit.csv` | `B=499`: `0.000 [0.000, 0.071]`; RFF/stat unchanged (`0.020`) |
| **Topology-Aware Mesh-GP (M4)** | Coordinate RFF-GP only | Implemented sparse SPD `(κ²I+L_n)⁻¹` Mesh-Matérn null | `topology_aware_null.csv` | Both `0.000` cFWER; `isoGP` collapses to `0.00` power; global centering couples disconnected `|r|` (`0.993`) |
| **Topology Stress & Ablation (M5)** | Single 3-cavity domain | 4 topologies (`no_hole`, `1_cav`, `3_cav`, `narrow_bridge`) × 5 arms | `topology_stress_ablation.csv` | On `three_cavities`: **`HiBSO_anisoGP = 0.87`** vs `FEM = 0.40`, `kNN = 0.47` (all `0.000` FPR) |
| **Stability & Full Profiling (M6)** | Pure RFF-GP generator timing only | 80% subsample stability + full-pipeline stage timing + peak RSS | `pipeline_profiling.csv` | `7.5×` boundary stability enrichment (`0.233` vs `0.031`); splines dominate full pipeline (70–84%, peak `955 MB`) |
| **BRCA1 Vignette & Real-Tissue kNN** | Nominal p-values; no real kNN row | Full-universe BH-FDR (`14,621` genes) + `SVG200` check + real BRCA1 `kNN-grad` | `zero_defect_checks.json` | **Less favourable:** 0 genes pass BH-FDR (`min q=0.546`); **stronger:** `HiBSO` beats `kNN-grad` (`0.464` vs `0.398`, `7×` lower interior FAR) |
| **Manuscript & Deliverables** | `main.pdf`, `supplementary.pdf` | Integrated M3–M6 results, Table S20–S21, honest caveats, `HiBSO_revised_manuscript.pdf` | LaTeX compile + automated audit | Clean compile, zero undefined refs |

## Remaining Limitations & Not-Run Items
- **StarTrail, SpaSEG, DiST** were not executed locally (classified honestly in `reports/SOTA_LITERATURE_AUDIT.md`).
- **BayesSpace** remains blocked under R 4.3.3 / Bioconductor 3.18 (`rsvd` unavailable).
- **Results that became less favourable after re-evaluation:** BRCA1 highlighted markers fail full-universe BH-FDR (`min q=0.546`); synthetic KKT positive control shows low standalone sensitivity (`p=0.322–1.000`); automatic extreme-SNR MSR fallback falsely triggered on `50%` of anisotropic GP nulls (not enabled); global mean-centering couples disconnected-component mean offsets in Mesh-Matérn (`|r|=0.993`).

