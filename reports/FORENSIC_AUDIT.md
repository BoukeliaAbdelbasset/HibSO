# Forensic Audit — HiBSO Master Research Revision

**Branch:** `revision/ncs-methodological-strengthening` (branched from `main` @ `5b18f8a`)  
**Audit Date:** December 22, 2026  
**Scope:** Full claim-to-code-to-result verification across `ready_HiBSO/`, `src/dasso/`, `results/submission/`, and `results/revision/`.

## 1. Scientific Implementation Map

| Manuscript Component | Equation / Definition | Source Function (`ready_HiBSO/code/`) |
|---|---|---|
| Domain & conforming hole-preserving triangulation | $\mathcal{T}$ over normalized $\Omega$ ($\sqrt{|\Omega|}=1$) | `hibso/geometry/triangulation.py::triangulate_domain` |
| Broken Bernstein–Bézier degree-$d$ basis ($d=1$ active) | $n_{\mathrm{loc}}=\binom{d+2}{2}=3$ | `hibso/splines/evaluation.py::point_matrix` |
| Charbonnier-regularized objective & half-quadratic IRLS | Eqs. (1)–(3); $A\succeq\varepsilon I$, $\varepsilon=10^{-6}$ | `hibso/models/hibso_l1.py::HiBSOL1Model.fit` |
| Anisotropic gradient-tensor RFF-GP null | 200 RFF frequencies, scalar $\gamma_s$ bisection | `hibso/null_models/anisotropic_gp.py::fit_aniso_gp_null`, `generate_aniso_gp_surrogate` |
| Uniform random-tie-break pooled Blom normal scores | Eq. (4); $Z_{\max}=\Phi^{-1}(199.5/200)=2.8070$ at $B=199$ | `hibso/gcie/cluster_inference.py::standardize_obs_and_loo` |
| Cluster-level max-statistic FWER inference | Eq. (5); $M_{\max}(b)=0$ when empty | `hibso/gcie/cluster_inference.py::run_cluster_permutation_inference` |
| Exact equality-constrained KKT Schur-complement solver | $S=U_R A^{-1} U_R^\top$, `schur_iter_refine` | `hibso/explainability/hard_constraint_solver.py::fit_constrained_hibso_l1` |
| Topology-aware mesh-GP null (Revision M4) | $C_{\mathrm{mesh}}=\sigma^2(\kappa^2 I + L_n)^{-1}$ | `scripts/run_ncs_revision_suite.py::_mesh_matern_null_setup` |

## 2. Claim-to-Code-to-Result Audit Table

| Manuscript Claim | Eq. / Method | Result Artifact | Status |
|---|---|---|---|
| Cross-patient geometry confounding ($\rho=0.536$–$0.687$ LOPO, 43 public slides) | 10 pure geometry features, Ridge/GAM/HistGBDT | `results/submission/metrics_registry.json` | **Reproduced** |
| Null calibration across 12 regimes ($R=100, B=199$): 10/12 CIs cover 0.05; 2/12 conservative | Eqs. (4)–(5) | `results/submission/null_audit/regime12_r100_b199.csv` | **Reproduced** |
| Anisotropic GP $R=500, B=199$: cFWER $=0.074$ $[0.053,0.101]$ (mildly anti-conservative) | Eqs. (4)–(5) | `results/submission/null_audit/r500_aniso_uneven.csv` | **Reproduced** (disclosed) |
| Edge FWER $=0.00$ across 12 regimes ($B=199$) | Blom ceiling $Z_{\max}=2.8070$ | `results/submission/null_audit/regime12_r100_b199.csv` | **Reproduced with caveat** (discrete ceiling) |
| Large-$N$ pure RFF-GP timing ($B=99$ uniform: $\beta=1.023$, $\beta_{\mathrm{surr}}=1.119$) | Pure RFF-GP generator | `results/submission/final_upgrade/table_s3_uniform_b99.csv` | **Reproduced** (scoped to generator only) |
| 942 real-tissue KKT solves (100% monotone, 99.5% public conv., 83× primal drop) | Schur + 1-step iter. refine | `results/submission/kkt_conditioning_summary.csv` | **Reproduced** |
| Real-tissue KKT regional necessity ($p=0.193$–$0.520$) | Equality-constrained $\Delta_R$ | `results/submission/unified_real_cohort_summary.csv` | **Reproduced (null)** |
| Synthetic KKT positive control (`1.2ℓ`: $p=1.000$; `2.0ℓ`: $p=0.322$) | Equality-constrained $\Delta_R$ | `results/submission/final_upgrade/kkt_pos_2ell_band.json` | **Low sensitivity** (reframing required) |
| Visium BRCA1 6-edge cluster DE (`14,621` genes, 0 survive BH-FDR $q<0.05$, min $q=0.546$) | Two-sided MWU + BH-FDR | `results/submission/final_upgrade/zero_defect_checks.json` | **Reproduced with correction** (exploratory only) |
| Real-tissue `kNN-grad (RFF-GP)` on Visium BRCA1 (`F1=0.398`, `HomFAR=0.106` vs HiBSO `0.464`, `0.015`) | Matched RFF-GP null | `results/submission/final_upgrade/zero_defect_checks.json` | **Reproduced** |

## 3. Reconciled Discrepancies
1. **24 cached vs. 23 loaded internal kidney slides:** One non-redistributable internal slide ($N_{\mathrm{raw}}=3{,}585$) exited Triangle with a C-level segfault under default tolerance (`0.004√|Ω|`). Earlier cached pre-triangulation benchmarks (Fig. 1a–b, Tables S17–S18) retained $n=24$; automated triangulation runs (Fig. 3d, Tables S2, S9, S10) use $23/24$.
2. **`GSE300147` RMSE rounding:** Harmonized to `0.960` across Tables S9, S11, S13, and `main.tex` (exact `0.959536`).
3. **Table S3 `B=99` vs `B=49`:** Noise-ratio/Type-I check at $N=12{,}000$ used $B=49$; uniform pure RFF-GP generator timing ran $B=99$ at all four $N$ values.

