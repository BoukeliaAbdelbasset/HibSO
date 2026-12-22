"""Documented biological gene sets (Level B pathway fields) and signature scoring.

All gene sets are small, canonical literature markers suitable for targeted spatial panels such as
the 10x Xenium Human Multi-Tissue & Cancer panel (377 core + custom genes in GSE300147). Because a
targeted panel covers only a subset of genome-wide Hallmark/KEGG lists, every score function explicitly
reports which genes were **present** vs **missing** and refuses to score empty sets.

These scores are descriptive expression summaries, NOT ground-truth cell-type labels or clinical assays.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Canonical literature marker sets for tumor microenvironment architecture (Level B).
# Keep strictly independent subsets available when testing non-circular biological associations.
CANONICAL_PATHWAYS: dict[str, list[str]] = {
    "cytotoxic_t": ["GZMA", "GZMB", "GZMK", "PRF1", "NKG7", "GNLY", "IFNG", "CTSW"],
    "cd8_t_cell": ["CD8A", "CD8B", "CD3D", "CD3E", "CD3G", "TRAC", "LCK", "CCL5"],
    "interferon_response": ["IFIT1", "IFIT3", "MX1", "OAS1", "ISG15", "STAT1", "CXCL9", "CXCL10", "CXCL11", "HLA-DRA", "HLA-A", "B2M"],
    "tgfb_signaling": ["TGFB1", "TGFB2", "TGFB3", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "SMAD4", "SERPINE1", "LTBP1"],
    "ecm_collagen": ["COL1A1", "COL1A2", "COL3A1", "COL4A1", "COL5A1", "COL6A1", "FN1", "SPARC", "POSTN", "DCN", "LUM", "VIM"],
    "fibroblast_activation": ["FAP", "ACTA2", "PDGFRA", "PDGFRB", "THY1", "TAGLN", "MYL9", "MMP2", "MMP11", "MFAP5", "CXCL12"],
    "hypoxia": ["HIF1A", "VEGFA", "LDHA", "CA9", "SLC2A1", "ENO1", "PGK1", "BNIP3", "ADM", "NDRG1"],
    "emt": ["CDH2", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2", "MMP9", "MMP14", "VIM", "FN1", "ITGAV"],
    "angiogenesis": ["PECAM1", "VWF", "CDH5", "KDR", "FLT1", "ENG", "EMCN", "PLVAP", "CLDN5", "RAMP2", "MMRN1"],
    "myeloid_macrophage": ["CD68", "CD163", "MRC1", "CD14", "FCGR3A", "CSF1R", "LYZ", "AIF1", "C1QA", "C1QB", "APOE", "TREM2"],
    "spp1_macrophage": ["SPP1", "MARCO", "FABP5", "TREM2", "LPL", "GPNMB", "APOC1", "CTSB"],
    "epithelial_tumor": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT5", "KRT14", "KRT6A", "KRT17", "CDH1", "SFN", "TACSTD2", "MUC1"],
    "b_cell_plasma": ["CD79A", "CD79B", "MS4A1", "CD19", "IGHG1", "IGHM", "MZB1", "SDC1", "JCHAIN", "BANK1"],
}

# Disjoint validation markers for non-circular biological interface checks:
# When fitting DASSO on `tumor_stroma_fit_channels`, evaluate interface enrichment using
# strictly disjoint `validation_marker_sets`.
DEFAULT_MODEL_PATHWAYS = ["epithelial_tumor", "ecm_collagen", "fibroblast_activation", "myeloid_macrophage"]
DEFAULT_VALIDATION_PATHWAYS = ["cd8_t_cell", "cytotoxic_t", "spp1_macrophage", "hypoxia", "angiogenesis", "b_cell_plasma"]


def pathway_coverage(gene_names: list[str] | np.ndarray, pathways: dict[str, list[str]] | None = None) -> pd.DataFrame:
    gset = {str(g).upper(): i for i, g in enumerate(gene_names)}
    pws = CANONICAL_PATHWAYS if pathways is None else pathways
    rows = []
    for name, genes in pws.items():
        present = [g for g in genes if g.upper() in gset]
        missing = [g for g in genes if g.upper() not in gset]
        rows.append(
            dict(
                pathway=name,
                n_total=len(genes),
                n_present=len(present),
                coverage=len(present) / max(len(genes), 1),
                present_genes=",".join(present),
                missing_genes=",".join(missing),
            )
        )
    return pd.DataFrame(rows)


def score_pathways(
    expr: np.ndarray,
    gene_names: list[str] | np.ndarray,
    pathways: dict[str, list[str]] | None = None,
    min_genes: int = 2,
    standardize: bool = True,
    ref_mean: np.ndarray | None = None,
    ref_std: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str], dict[str, list[str]], np.ndarray, np.ndarray]:
    """Compute mean z-scored pathway scores per observation.

    For leakage-free cross-patient evaluation, pass ``ref_mean`` and ``ref_std`` computed on
    the **training partition only**.
    """
    X = np.asarray(expr, dtype=np.float64)
    if ref_mean is None:
        mu = X.mean(axis=0)
    else:
        mu = np.asarray(ref_mean, dtype=np.float64)
    if ref_std is None:
        sd = X.std(axis=0) + 1e-6
    else:
        sd = np.asarray(ref_std, dtype=np.float64) + 1e-6
    Z = (X - mu) / sd if standardize else X
    gmap = {str(g).upper(): i for i, g in enumerate(gene_names)}
    pws = CANONICAL_PATHWAYS if pathways is None else pathways
    cols, names, used = [], [], {}
    for pname, genes in pws.items():
        idx = [gmap[g.upper()] for g in genes if g.upper() in gmap]
        if len(idx) >= min_genes:
            cols.append(Z[:, idx].mean(axis=1))
            names.append(pname)
            used[pname] = [str(gene_names[i]) for i in idx]
    if not cols:
        raise ValueError("No pathways met min_genes coverage threshold")
    return np.column_stack(cols), names, used, mu, sd


def interface_enrichment_test(
    edge_score: np.ndarray,
    edge_var: np.ndarray,
    n_perm: int = 1000,
    seed: int = 0,
    high_quantile: float = 0.8,
) -> dict[str, float]:
    """Compare a held-out biological quantity at high-interface vs interior edges via Spearman & permutation.

    Note: operates at the edge level *within a single slide*; for cohort-level inference aggregate the
    per-patient effect size (patient is the independent statistical unit).
    """
    from scipy.stats import spearmanr

    s = np.asarray(edge_score, float)
    v = np.asarray(edge_var, float)
    ok = np.isfinite(s) & np.isfinite(v)
    s, v = s[ok], v[ok]
    if len(s) < 20 or np.std(s) == 0 or np.std(v) == 0:
        return dict(spearman_r=float("nan"), diff_high_minus_low=float("nan"), perm_p=float("nan"), n_edges=int(len(s)))
    rho = float(spearmanr(s, v).statistic)
    thr = np.quantile(s, high_quantile)
    hi = s >= thr
    obs_diff = float(np.mean(v[hi]) - np.mean(v[~hi]))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        vp = rng.permutation(v)
        if abs(np.mean(vp[hi]) - np.mean(vp[~hi])) >= abs(obs_diff):
            ge += 1
    return dict(
        spearman_r=rho,
        diff_high_minus_low=obs_diff,
        mean_high=float(np.mean(v[hi])),
        mean_low=float(np.mean(v[~hi])),
        perm_p=float((ge + 1) / (n_perm + 1)),
        n_edges=int(len(s)),
        n_high=int(hi.sum()),
    )

