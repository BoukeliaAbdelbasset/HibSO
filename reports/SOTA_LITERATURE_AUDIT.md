# Task-Aware SOTA Literature Audit (Verified through December 22, 2026)

Every method below is classified strictly by what problem it solves—never conflating domain segmentation with calibrated statistical discontinuity inference.

## Group 1 — Statistical Discontinuity & Spatial-Gradient Inference (Direct Competitors)

| Method | Publication & DOI | Core Objective | Hypothesis Test? | Irregular Cavities? | Code / Status |
|---|---|---|---|---|---|
| **HiBSO** (this work) | Manuscript | Broken P1-spline jumps + geometry-conditioned null + cluster-FWER | **Yes** (approx. parametric bootstrap) | **Yes** (Triangle hole-preserving) | MIT (`ready_HiBSO/code/`) |
| **StarTrail** | Chen et al., *J. Am. Stat. Assoc.* (2026), `10.1080/01621459.2026.2654225` | Scalable NNGP 2D spatial gradients & "cliff genes" | Gradient posterior / peak curves | Euclidean NNGP (no explicit cavity mesh) | **Not evaluated locally** (external R/C++ pkg) |
| **fdaPDE** (SR-PDE) | Sangalli et al., *JRSS-B* (2013), `10.1111/rssb.12009` | Smooth penalized FEM regression on irregular domains | No discontinuity test | **Yes** (conforming FEM mesh) | **Executed locally** (v1.1.26) |
| **TV-lagged** | Vogel & Oman, *SISC* (1996), `10.1137/0917016` | Piecewise-constant edge-preserving denoising | No discontinuity test | Graph/mesh dependent | **Executed locally** |
| **SpatialDE** | Svensson et al., *Nat. Methods* (2018), `10.1038/nmeth.4636` | Spatially variable genes (GP variance test) | Global SVG test (not local jump) | No | Complementary reference |

## Group 2 — Boundary-Aware Segmentation & Tiling (Complementary)

| Method | Publication & DOI | Objective | Hypothesis Test? | Status |
|---|---|---|---|---|
| **Tessera** | Stein et al., *Nat. Commun.* (2026), `10.1038/s41467-026-80509-5` | Multicellular tiling via Delaunay + discrete Morse theory | No (tessellation) | **Executed locally** (v0.1.13) |
| **SpaSEG** | *Genome Biology* **26**, 230 (2025), `10.1186/s13059-025-03697-1` | Unsupervised CNN multi-task SRT segmentation & SVG | No | **Not evaluated locally** (literature comparison) |
| **DISSECT** | He et al., *Nat. Comput. Sci.* **6**(7), 718–731 (2026), `10.1038/s43588-026-01020-x` | Image + ST cell segmentation | No | Literature comparison |

## Group 3 — Spatial-Domain & Niche Representation Learning (Complementary)

| Method | Publication & DOI | Objective | Status |
|---|---|---|---|
| **STAGATE** | Dong & Zhang, *Nat. Commun.* (2022), `10.1038/s41467-022-29439-6` | Graph attention autoencoder domains | **Executed locally** (v1.0.0) |
| **GraphST** | Long et al., *Nat. Commun.* (2023), `10.1038/s41467-023-36796-3` | Contrastive GNN domains | **Executed locally** (v1.1.1) |
| **SpaGCN** | Hu et al., *Nat. Methods* (2021), `10.1038/s41592-021-01255-8` | GCN domains + SVGs | **Executed locally** (v1.2.7) |
| **BayesSpace** | Zhao et al., *Nat. Biotechnol.* (2021), `10.1038/s41587-021-00935-2` | Lattice MRF subspot clustering | Install blocked (`rsvd` unavailable for R 4.3.3/Bioc 3.18) |
| **DiST** | *Brief. Bioinform.* **27**(5) (2026), `10.1093/bib/bbag600` | Self-supervised tensor heterophilous ST clustering | **Not evaluated locally** |
| **Novae** | Blampey et al., *Nat. Methods* **22**(12), 2539–2550 (2025), `10.1038/s41592-025-02899-6` | Graph foundation model for ST | Literature comparison |

## Group 4 — Spatial Null Models & Recent Benchmarks

| Resource | Publication & DOI | Key Takeaway |
|---|---|---|
| **MSR** | Wagner & Dray, *Methods Ecol. Evol.* (2015), `10.1111/2041-210X.12407` | Moran spectral randomization on irregular graphs; leaks smooth orthogonal residuals under truncation above $N=850$ |
| **Kang et al. (2025)** | *Nucleic Acids Research* (Apr 2025) | Benchmarked **19 spatial-domain methods** across **30 real + 27 synthetic datasets**; no single method wins universally |
| **Wang, Xin et al. (2026)** | *Genome Biology* (Dec 2026) | Benchmarked **16 spatial-domain methods** (incl. BayesSpace, BANKSY, MENDER, STAGATE, GraphST, SpaGCN, CellCharter, NicheCompass, SpaceFlow) for **niche identification**; default configurations routinely miss true niche boundaries |

## Novelty Repositioning vs. StarTrail, DiST, SpaSEG, fdaPDE & MSR
- **vs. StarTrail:** StarTrail estimates continuous NNGP spatial gradients and identifies "cliff genes" in Euclidean coordinates; HiBSO explicitly triangulates punctured/cavity-bearing domains, conditions broken-spline jumps against an anisotropic/topology-aware null, and runs cluster-level FWER inference.
- **vs. SpaSEG / DiST:** Both optimize unsupervised spatial-domain clustering/representation rather than providing calibrated null hypothesis tests against smooth spatially autocorrelated fields.
- **vs. fdaPDE:** Shares conforming irregular-domain FEM discretization, but smooths across discontinuities and lacks jump-operator null calibration.
- **vs. MSR:** Truncated MSR leaks smooth residuals when $K \ll N$; HiBSO introduces a scalable parametric-bootstrap RFF-GP null (and compares it directly against a sparse graph-Matérn mesh-aware null in Revision M4).

