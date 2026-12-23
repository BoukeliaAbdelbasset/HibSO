# HiBSO V8 User Manual

HiBSO performs geometry-conditioned statistical inference of spatial expression interfaces on irregular, cavity-bearing tissue domains. This manual explains how to install the package, format new spatial transcriptomics cases, run single-sample or batch analyses, calibrate external domain detectors with `HiBSO-Calibrate`, and interpret the generated reports.

---

## 1. Installation and Verification

```bash
git clone https://github.com/BoukeliaAbdelbasset/HiBSO.git
cd HiBSO
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pytest tests/ -q
```

Optional R dependencies (`SigDoTS`, `fdaPDE`, `spNNGP`) are only required when reproducing peer baseline comparisons.

---

## 2. Supported Input Formats

`scripts/hibso_run_case.py` accepts three input layouts (plus optional annotations, cavity masks, and external detector outputs):

### 2.1 Generic CSV/TSV pair
- `coords.csv`: columns `x`, `y` (or `pxl_col`, `pxl_row`, `x_centroid`, `y_centroid`), with optional `barcode` / `cell_id` / `id`.
- `expr.csv`: numeric gene counts, log-normalized expression, or precomputed spatial PCs/factors, with matching ID column or identical row order.

### 2.2 10x Visium
- `--visium-h5 filtered_feature_bc_matrix.h5`
- `--positions tissue_positions_list.csv` (Space Ranger v1 headerless or v2+ headered format; filters `in_tissue == 1`).

### 2.3 AnnData (`.h5ad`)
- `--h5ad sample.h5ad` containing `obsm['spatial']` (first two columns used as `(x, y)`) and expression matrix `X`. Optional annotation column detected automatically from `region`, `annotation`, `layer`, `domain`, or `pathologist_label`.

### 2.4 Optional inputs
- `--annotations annotations.csv`: discrete spot/cell labels (columns: optional ID + `label`/`region`/`annotation`/`layer`/`domain`). Used for boundary-agreement evaluation (`F1@1.0l`, `HD95`, `Hom. FAR`, `Cav. FAR`) and annotation-ribbon Rao score checks.
- `--cavities-json cavities.json`: GeoJSON `FeatureCollection` or JSON list of hole coordinate rings subtracted from the domain polygon.
- `--external-labels labels.csv` or `--external-scores edges.csv`: activates `HiBSO-Calibrate` wrapper mode around outputs from any external tool (e.g., SpaSEG, DiST, StarTrail, Leiden).

---

## 3. Running Single Samples and Batches

### 3.1 Single generic CSV case
```bash
python scripts/hibso_run_case.py \
  --sample-id CASE_01 \
  --coords data/CASE_01_coords.csv \
  --expr data/CASE_01_expr.csv \
  --annotations data/CASE_01_labels.csv \
  --out-dir reports \
  --B 199 \
  --seed 42
```

### 3.2 Single 10x Visium sample (with `B=499` for Mesh-TFCE + Cluster BH/BY/e-BH)
```bash
python scripts/hibso_run_case.py \
  --sample-id Visium_BRCA1 \
  --visium-h5 data/brca1_filtered_feature_bc_matrix.h5 \
  --positions data/tissue_positions_list.csv \
  --annotations data/brca1_metadata.tsv \
  --out-dir reports \
  --B 499 \
  --null-model v8_unified
```

### 3.3 `HiBSO-Calibrate` plug-in wrapper mode
```bash
python scripts/hibso_run_case.py \
  --sample-id CASE_01_SpaSEG \
  --coords data/CASE_01_coords.csv \
  --expr data/CASE_01_expr.csv \
  --external-labels data/CASE_01_spaseg_domains.csv \
  --out-dir reports \
  --B 199
```

### 3.4 Batch manifest (`cases_manifest.csv`)
Create a CSV listing one sample per row (unused columns may be blank; relative paths resolve relative to the manifest directory):

```csv
sample_id,visium_h5,positions,coords,expr,h5ad,annotations,B,seed
Visium_01,data/v1.h5,data/pos1.csv,,,,data/ann1.tsv,499,42
Custom_02,,,data/c2.csv,data/e2.csv,,data/ann2.csv,199,7
Xenium_03,,,,,data/x3.h5ad,,199,42
```

Run the entire batch:

```bash
python scripts/hibso_run_case.py --manifest cases_manifest.csv --out-dir reports
```

---

## 4. Output Directory Structure

For each `<sample_id>`, the runner writes:

```text
reports/
  cohort_summary.csv
  <sample_id>/
    report_<sample_id>.html    # Self-contained HTML report with embedded 3-panel PNG
    report_<sample_id>.md      # Concise Markdown summary
    metrics_<sample_id>.json   # Machine-readable metrics, GoF axes, input SHA256 hashes
    edges_<sample_id>.csv      # Per-edge midpoints, length, J0, Z_GCIE, flags
```

---

## 5. Interpreting Your Results

### 5.1 Split-Conformal Trust Badge (`PASS` / `CAUTION` / `ABSTAIN`)
Before relying on confirmatory p-values, check the Trust Badge computed from three residual-based goodness-of-fit axes calibrated at `alpha_FA = 0.05` (`tau_FA = 2.151`, `n_cal = 520`):
- **`PASS`** (`max(T_dir+, T_rot, T_tail) < 0.70 * tau_FA`): residual correlation, orientation stability, and tail behavior fall inside the calibrated null family.
- **`CAUTION`** (`0.70 * tau_FA <= score < tau_FA`): borderline fit; inspect panel 3 and consider `B = 499` or `--null-model fem_spde_alpha4`.
- **`ABSTAIN`** (`score >= tau_FA`): severe misspecification detected (e.g., global orientation error, doubled lengthscale, rotating anisotropy, or heavy upper tails). Treat flagged edges strictly as exploratory rankings (`Z_GCIE`), not confirmatory discoveries.

### 5.2 Null Models (`--null-model`)
- `v8_unified` (default): uses the Student-t scale-mixture anisotropic RFF-GP null with trimmed `Q_Nh` semivariogram (`aniso_gp_v8_robust`), automatically dispatching to the Fuglstad nonstationary Galerkin `FEM-SPDE (alpha=4, nu=3)` generator (`nonstationary_fem_spde_alpha4`) when patchwise axial Rayleigh dispersion `T_rot >= 1.5`.
- `aniso_gp_v8`: forces the stationary robust RFF-GP null.
- `fem_spde_alpha4`: forces the nonstationary Galerkin `FEM-SPDE (alpha=4)` null.

### 5.3 Inference Axes: `Z_GCIE`, `Mesh-TFCE-FWER`, `BH/BY`, `e-BH`, and Cavity Flags
- **`Z_GCIE`**: pooled exchangeable Hazen normal scores per interior edge. Use for continuous ranking or matched-budget visualization (e.g., top 8%).
- **`tfce_fwer`**: length-weighted Mesh Threshold-Free Cluster Enhancement (seed-grown from `p_fwer_edge <= 0.05` peaks). Controls strong family-wise error across the entire tissue section; empty sets on smooth or low-spot-count sections (e.g., legacy ST or cortical layers) are expected conservative behavior.
- **`cluster_bh` / `cluster_by` / `cont_ebh`**: cluster-level FDR controls evaluated over at most `K <= 15` spatially separated candidate clusters (`B = 499` recommended).
- **`cavity_rim`**: flags interior edges within `1.5 * ell_med` of any internal tissue cavity boundary. In `HiBSO-Calibrate` mode, unconfirmed cavity-rim flags are automatically suppressed.

### 5.4 Base-Hessian Rao Score `T_LM(R)`
When a significant cluster or annotation boundary is available, `metrics_<sample_id>.json` reports the primal–dual generalized Rao score `T_LM(R)` and surrogate-calibrated `p_lm_vs_surr`, testing whether enforcing continuity across the candidate region induces a larger quadratic objective increase than expected under the fitted spatial null.

