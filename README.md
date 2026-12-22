# HiBSO — Hierarchical Broken-Spline Operator

Geometry-conditioned statistical inference of spatial interfaces on irregular biological domains with cavities.

**Authors:** Abdelbasset Boukelia (CRBt, Constantine, Algeria; `a.boukelia@crbt.dz`) & Rabah Lebsir (Université 8 Mai 1945 Guelma, Algeria; `rabah.lebsir@univ-guelma.dz`)  
**Repository:** https://github.com/BoukeliaAbdelbasset/HiBSO  
**License:** MIT (code); public datasets retain their original licenses (see `manifests/external_validation_manifest.csv`).

> **Note on data governance:** No non-redistributable internal kidney slides (`Meylan et al., Immunity 2022`) are included in this repository. All public benchmarks use freely available datasets with verified SHA256 checksums.

## Overview

HiBSO combines:
1. **Charbonnier-regularized broken Bernstein–Bézier splines** ($d=1$ piecewise-affine active instantiation on conforming hole-preserving triangulations; strictly convex under Gaussian fidelity with ridge $\varepsilon > 0$).
2. **Anisotropic gradient-tensor random-Fourier-feature Gaussian-process (RFF-GP) null** matched to the empirical $k$NN-MAD noise scale $\hat{\sigma}_{\mathrm{kNN}}$ (pure generator exhibits near-linear scaling $O(N^{1.02})$ across $N=500$–$12{,}000$; SuperLU spline solves account for 70–84% of full-pipeline time).
3. **Uniform random-tie-break pooled Blom normal scores** and vertex-adjacent cluster-level maximum-statistic family-wise error rate (FWER) inference (approximate parametric-bootstrap calibration).
4. **Exact equality-constrained Karush–Kuhn–Tucker (KKT) regional counterfactuals** via rank-revealing SVD and Schur-complement iterative refinement.

## Installation

```bash
conda env create -f environment.yml
conda activate hibso
pip install -e ".[dev]"
```

For the optional peer R baselines (`fdaPDE 1.1.26`, `Tessera 0.1.13`), see `r_requirements.txt`.

## Quickstart (< 60 s)

```bash
# Run unit tests
pytest tests/ -q

# Run fast synthetic end-to-end verification (convexity, RFF-GP null, KKT Schur solve)
python scripts/run_smoke_test.py
```

## Reproducing Published Results

1. **Download and SHA256-verify external public benchmarks** (13 files: Visium BRCA1, Visium HD CRC P2 Zenodo `10.5281/zenodo.11402686`, Xenium BRCA Rep1):
   ```bash
   python scripts/download_public_data.py --out data/raw/external
   ```
   Public HEST-1k and GEO `GSE300147` cohorts follow their upstream terms (pointers printed by the script).
2. **Run end-to-end benchmark suite** (seeded, writes checksummed outputs):
   ```bash
   bash scripts/run_all_benchmarks.sh
   ```
3. **Regenerate Figs. 1–6 and Extended Data Figs. 1–3**:
   ```bash
   python scripts/generate_figures.py
   ```
4. **Reproduce the revision audits (calibration, Mesh-GP null, 4-topology 5-arm ablation, stability & profiling)**:
   ```bash
   python scripts/run_ncs_revision_fast.py
   ```
5. **Verify every manuscript number against `results_registry/metrics_registry.json`**:
   ```bash
   python scripts/verify_facts.py --latex ../latex
   ```

## Repository Structure

```text
hibso/              Core Python package (geometry, splines, optimization, null_models, gcie, explainability)
baselines/          Isolated wrappers for fdaPDE, STAGATE, GraphST, SpaGCN, Tessera
scripts/            Data download, smoke test, revision suite, figure generation, fact verifier
manifests/          SHA256-verified external file manifest and 120 -> 118 -> 89 cohort reconciliation
results_registry/   Frozen metrics_registry.json (with SHA256 checksums) backing manuscript tables/figures
results_revision/   Calibration, topology-aware Mesh-GP, 4-topology ablation, profiling, and BRCA1 BH-FDR outputs
reports/            Forensic, SOTA literature, mathematical/statistical, and reproducibility audit reports
tests/              Pytest suite (strict convexity, tie-breaking, KKT Schur residuals, RFF-GP scaling)
```

## Citation

See `CITATION.cff` for machine-readable citation metadata.

# HibSO
