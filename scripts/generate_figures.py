#!/usr/bin/env python3
"""Generate clean, publication-grade submission figures from metrics_registry.json and CSVs.

Outputs strictly to `manuscript/figures_submission/` with zero internal version tags,
git hashes, raw snake_case identifiers, or overlapping labels.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REG_PATH = ROOT / "results/submission/metrics_registry.json"
OUT_DIR = ROOT / "manuscript/figures_submission"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

C_BLUE = "#1f6fa5"
C_TEAL = "#2a9d8f"
C_ORANGE = "#d97706"
C_RED = "#c0392b"
C_GRAY = "#64748b"
C_DARK = "#1e293b"
C_PURPLE = "#6d28d9"

REGIME_LABEL = {
    "anisotropic_gp": "Anisotropic GP",
    "correlated_genes": "Correlated genes",
    "correlated_gp": "Correlated GP",
    "disconnected_components": "Disconnected comp.",
    "heteroscedastic": "Heteroscedastic",
    "linear_trend": "Linear trend",
    "mixed_all": "Mixed all",
    "non_gaussian_t3": "Heavy-tailed t(3)",
    "nonlinear_trend": "Nonlinear trend",
    "smooth_field": "Smooth field",
    "three_cavity": "Three cavities",
    "uneven_density": "Uneven density",
}


def _cohort_short(c: str) -> str:
    return {
        "Public_Verified_Visium_Cancer": "Public Visium\n(n=22)",
        "HEST_Xenium_Cancer": "HEST Xenium\n(n=11)",
        "GSE300147_HNSCC": "GSE300147\n(n=10)",
        "Internal_Kidney_INT1-24": "Internal kidney*\n(n=24)",
        "HEST_Healthy_Visium": "Healthy Visium\n(n=16)",
    }.get(c, c)


def make_fig1(reg: dict) -> None:
    pub = reg["public_cohorts"]
    priv = reg["internal_non_redistributable"]
    order = [
        ("Public_Verified_Visium_Cancer", pub),
        ("HEST_Xenium_Cancer", pub),
        ("GSE300147_HNSCC", pub),
        ("Internal_Kidney_INT1-24", priv),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4))

    ax = axes[0, 0]
    w_rows = [[x for x in src["geometry_3model_within"] if x["cohort"] == c][0] for c, src in order]
    x = np.arange(len(order))
    bw = 0.25
    ax.bar(x - bw, [r["r2_ridge_mean"] for r in w_rows], bw, color=C_BLUE, label="Ridge")
    ax.bar(x, [r["r2_gam_mean"] for r in w_rows], bw, color=C_TEAL, label="Spline-GAM")
    ax.bar(x + bw, [r["r2_gbm_mean"] for r in w_rows], bw, color=C_ORANGE, label="HistGBDT")
    ax.axvline(2.5, color="#94a3b8", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([_cohort_short(c) for c, _ in order], fontsize=6.5)
    ax.set_ylabel("Within-slide 5-fold CV $R^2$")
    ax.set_title("a  Within-slide geometry predictability")
    ax.set_ylim(0, 0.30)
    ax.legend(frameon=False, ncol=3, loc="upper left")

    ax = axes[0, 1]
    l_rows = [[x for x in src["geometry_cross_patient_lopo"] if x["cohort"] == c][0] for c, src in order]
    ax.bar(x - bw, [r["spearman_ridge_mean"] for r in l_rows], bw, color=C_BLUE, label="Ridge")
    ax.bar(x, [r["spearman_gam_mean"] for r in l_rows], bw, color=C_TEAL, label="Spline-GAM")
    ax.bar(x + bw, [r["spearman_gbm_mean"] for r in l_rows], bw, color=C_ORANGE, label="HistGBDT")
    ax.axvline(2.5, color="#94a3b8", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([_cohort_short(c) for c, _ in order], fontsize=6.5)
    ax.set_ylabel("Unseen-patient LOPO Spearman $\\rho$")
    ax.set_title("b  Cross-patient raw jump predictability")
    ax.set_ylim(0, 0.80)

    ax = axes[1, 0]
    feats = [
        ("local_density", "Local density"),
        ("h_e", "Element height $h_e$"),
        ("area_sum", "Adjacent area sum"),
        ("dist_outer_bdy", "Outer-boundary dist."),
        ("ell", "Edge length $\\ell_e$"),
        ("dist_cavity", "Internal-cavity dist."),
    ]
    fi_pub = pub["geometry_feature_importance"]
    vals_pv = [r for r in fi_pub if r["cohort"] == "Public_Verified_Visium_Cancer"][0]
    vals_hx = [r for r in fi_pub if r["cohort"] == "HEST_Xenium_Cancer"][0]
    vals_gs = [r for r in fi_pub if r["cohort"] == "GSE300147_HNSCC"][0]
    y = np.arange(len(feats))[::-1]
    ax.barh(y + 0.22, [vals_pv[k] for k, _ in feats], 0.22, color=C_BLUE, label="Public Visium")
    ax.barh(y, [vals_hx[k] for k, _ in feats], 0.22, color=C_TEAL, label="HEST Xenium")
    ax.barh(y - 0.22, [vals_gs[k] for k, _ in feats], 0.22, color=C_ORANGE, label="GSE300147")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in feats], fontsize=6.7)
    ax.set_xlabel("Normalized |Ridge coefficient|")
    ax.set_title("c  Top geometry confounders (public)")
    ax.legend(frameon=False, loc="lower right")

    # (d) Four-stage audit with explicit solid (geom.) and dashed (perm.) legend handles
    ax = axes[1, 1]
    g_pub = pub["gcie_real_b199"]
    stages = ["Raw $J_0$", "Null-centered", "$Z_{\\mathrm{GCIE}}$", "Cluster-FWER"]
    sx = np.arange(len(stages))
    geom_keys = ["rho_geom_raw_mean", "rho_geom_centered_mean", "rho_geom_z_gcie_mean", "rho_geom_cluster_sig_mean"]
    perm_keys = ["rho_perm_raw_mean", "rho_perm_centered_mean", "rho_perm_z_gcie_mean", "rho_perm_cluster_sig_mean"]
    for c_key, marker, col in [
        ("Public_Verified_Visium_Cancer", "o", C_BLUE),
        ("HEST_Xenium_Cancer", "s", C_TEAL),
        ("GSE300147_HNSCC", "^", C_ORANGE),
    ]:
        row = [r for r in g_pub if r["cohort"] == c_key][0]
        ax.plot(sx, [row[k] for k in geom_keys], marker=marker, color=col, lw=1.35, ms=4.4)
        ax.plot(sx, [row[k] for k in perm_keys], marker=marker, color=col, lw=1.05, ls="--", ms=3.4, alpha=0.72)
    ax.axhline(0.0, color="#64748b", lw=0.7, ls=":")
    ax.set_xticks(sx)
    ax.set_xticklabels(stages, fontsize=6.7)
    ax.set_ylabel("Spearman $\\rho$")
    ax.set_ylim(-0.30, 0.80)
    ax.set_title("d  Four-stage correlation audit")
    handles = [
        Line2D([0], [0], color=C_BLUE, marker="o", lw=1.3, ms=4.0, label="Public Visium"),
        Line2D([0], [0], color=C_TEAL, marker="s", lw=1.3, ms=4.0, label="HEST Xenium"),
        Line2D([0], [0], color=C_ORANGE, marker="^", lw=1.3, ms=4.0, label="GSE300147"),
        Line2D([0], [0], color=C_DARK, lw=1.3, ls="-", label="vs. geometry"),
        Line2D([0], [0], color=C_DARK, lw=1.1, ls="--", label="vs. permuted refit"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=5.8, ncol=1)

    fig.text(0.01, -0.01, "*Internal kidney cohort (n=24) is non-redistributable and shown separately from public cohorts.", fontsize=6.2, color=C_GRAY)
    plt.tight_layout(h_pad=1.7, w_pad=2.1)
    fig.savefig(OUT_DIR / "fig1_geometry_confounding_gcie.pdf")
    plt.close(fig)


def make_fig2(reg: dict) -> None:
    ln = pd.read_csv(ROOT / "results/submission/null_audit/large_n_scaling.csv")
    sa = pd.read_csv(ROOT / "results/submission/null_audit/standardization_ablation.csv")
    r12 = pd.read_csv(ROOT / "results/submission/null_audit/regime12_r100_b199.csv")
    r500 = pd.read_csv(ROOT / "results/submission/null_audit/r500_aniso_uneven.csv")
    spw = pd.read_csv(ROOT / "results/submission/null_audit/step33_power_sweep.csv")

    fig = plt.figure(figsize=(7.6, 5.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.18], hspace=0.45, wspace=0.42)

    ax = fig.add_subplot(gs[0, 0])
    nx = np.arange(len(ln))
    ax.plot(nx, ln["sigma_knn_ratio_mean"], "o-", color=C_BLUE, lw=1.6, ms=5.5, label="$\\hat{\\sigma}_{\\mathrm{kNN}}$ ratio (mean)")
    ax.fill_between(nx, ln["sigma_knn_ratio_min"], ln["sigma_knn_ratio_max"], color=C_BLUE, alpha=0.14, label="Min–max across seeds")
    ax.axhspan(0.95, 1.05, color=C_TEAL, alpha=0.14, label="Target band [0.95, 1.05]")
    ax.axhline(1.0, color="#64748b", lw=0.7, ls=":")
    ax.set_xticks(nx)
    ax.set_xticklabels([f"{int(v):,}" for v in ln["N"]])
    ax.set_xlabel("Spatial observations $N$")
    ax.set_ylabel("Surrogate / observed $\\hat{\\sigma}_{\\mathrm{kNN}}$")
    ax.set_ylim(0.84, 1.18)
    ax.set_title("a  Large-$N$ null scale fidelity (cFWER $\\leq 0.05$)")
    for i, r in ln.iterrows():
        ax.text(i, 0.855, f"cFWER\n{r['cluster_fwer05']:.2f}", ha="center", va="bottom", fontsize=5.7, color=C_DARK)
    ax.legend(frameon=False, loc="upper left", fontsize=5.9)

    ax = fig.add_subplot(gs[0, 1])
    regs = ["smooth_field", "correlated_gp", "anisotropic_gp"]
    reg_lbl = ["Smooth", "Corr. GP", "Aniso. GP"]
    modes = [("mad", "Legacy MAD", C_RED), ("log_mad", "LOO log-MAD", C_ORANGE), ("normal_scores", "Pooled normal scores", C_TEAL)]
    rx = np.arange(len(regs))
    bw = 0.25
    for k, (m, lbl, col) in enumerate(modes):
        vals = [float(sa[(sa["regime"] == rg) & (sa["standardize"] == m)]["mean_z"].iloc[0]) for rg in regs]
        ax.bar(rx + (k - 1) * bw, vals, bw, color=col, label=lbl)
    ax.axhline(0.0, color="#334155", lw=0.8)
    ax.axhspan(-0.15, 0.15, color=C_TEAL, alpha=0.10)
    ax.set_xticks(rx)
    ax.set_xticklabels(reg_lbl)
    ax.set_ylabel("Null mean $Z_{\\mathrm{GCIE}}$")
    ax.set_title("b  Standardization removes null skew")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0)

    ax = fig.add_subplot(gs[1, 0])
    r12s = r12.sort_values("cluster_fwer05", ascending=True).reset_index(drop=True)
    y = np.arange(len(r12s))
    ax.errorbar(
        r12s["cluster_fwer05"], y,
        xerr=[r12s["cluster_fwer05"] - r12s["cluster_fwer_ci_lo"], r12s["cluster_fwer_ci_hi"] - r12s["cluster_fwer05"]],
        fmt="o", color=C_BLUE, ecolor=C_BLUE, elinewidth=1.0, capsize=2.0, ms=4.0, label="Cluster FWER (R=100, 95% CP)",
    )
    # Overlay R=500 follow-up diamonds for Anisotropic GP and Uneven density
    r5_map = r500.set_index("regime")
    for yi, rg in enumerate(r12s["regime"]):
        if rg in r5_map.index:
            rr = r5_map.loc[rg]
            ax.errorbar(
                rr["cluster_fwer05"], yi + 0.22,
                xerr=[[rr["cluster_fwer05"] - rr["cluster_fwer_ci_lo"]], [rr["cluster_fwer_ci_hi"] - rr["cluster_fwer05"]]],
                fmt="D", color=C_PURPLE, ecolor=C_PURPLE, elinewidth=1.0, capsize=1.8, ms=3.4,
                label="R=500 check" if rg == "anisotropic_gp" else None,
            )
    ax.scatter(r12s["edge_type1_p05_mean"], y - 0.20, marker="s", s=14, color=C_ORANGE, label="Edge Type-I ($p\\leq 0.05$)")
    ax.scatter(r12s["edge_fwer05"], y - 0.02, marker="^", s=13, color=C_TEAL, label="Edge FWER (all 0.00*)")
    ax.axvline(0.05, color=C_RED, ls="--", lw=0.9, label="Nominal $\\alpha=0.05$")
    ax.set_yticks(y)
    ax.set_yticklabels([REGIME_LABEL.get(s, s) for s in r12s["regime"]], fontsize=6.1)
    ax.set_xlabel("Empirical error rate ($B=199$)")
    ax.set_xlim(-0.01, 0.20)
    ax.set_title("c  12-regime null (10/12 CIs cover 0.05)")
    ax.legend(frameon=False, loc="lower right", fontsize=5.2)

    ax = fig.add_subplot(gs[1, 1])
    sub_a = spw[(spw["null_variant"] == "aniso_gp_rff") & (np.isclose(spw["sigma"], 0.08))].sort_values("jump")
    sub_m = spw[(spw["null_variant"] == "msr_bandlimited_k6") & (np.isclose(spw["sigma"], 0.08))].sort_values("jump")
    ax.plot(sub_a["jump"], sub_a["cluster_fwer_power"], "o-", color=C_BLUE, lw=1.6, ms=4.8, label="Aniso. RFF-GP (cFWER)")
    ax.plot(sub_m["jump"], sub_m["cluster_fwer_power"], "s--", color=C_TEAL, lw=1.4, ms=4.3, label="Band-ltd. MSR (k=6)")
    ax.plot(sub_a["jump"], sub_a["edge_off_bdy_fpr_p05"], "^:", color=C_RED, lw=1.1, ms=3.8, label="Off-bdy edge FPR")
    ax.axhline(0.80, color="#94a3b8", ls="--", lw=0.7)
    ax.axhline(0.05, color=C_RED, ls=":", lw=0.7)
    ax.set_xlabel("Step contrast $\\Delta$ ($33^\\circ$, 3 cavities, $\\sigma=0.08$)")
    ax.set_ylabel("Power / false-positive rate")
    ax.set_ylim(-0.02, 1.06)
    ax.set_title("d  Step-detection power ($R=20$)")
    ax.legend(frameon=False, loc="center right", fontsize=5.9)

    fig.text(0.01, -0.01, "*Edge FWER = 0.00 at B=199 reflects the Hazen max-score ceiling (Z_max = 2.807); 2/12 regimes are significantly conservative ([0.000, 0.036]).", fontsize=5.9, color=C_GRAY)
    fig.savefig(OUT_DIR / "fig2_null_scaling_calibration_power.pdf")
    plt.close(fig)


def make_fig3(reg: dict) -> None:
    kkt = pd.read_csv(ROOT / "results/submission/kkt_conditioning_summary.csv")
    pe = pd.read_csv(ROOT / "results/submission/baselines/pathway_expansion_summary.csv")
    uni = pd.read_csv(ROOT / "results/submission/unified_real_cohort_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4))

    ax = axes[0, 0]
    rp = kkt[(kkt["scope"] == "public_all") & (kkt["schur_solver"] == "superlu_schur")].iloc[0]
    ri = kkt[(kkt["scope"] == "internal_int1_24") & (kkt["schur_solver"] == "superlu_schur")].iloc[0]
    labels = ["Constraint rank $r$", "Min. SV ratio ($\\log_{10}$)", "Dropped SVD rows", "Cavity-edge frac.", "Hole count"]
    cols = ["rho_cond_vs_rank", "rho_cond_vs_log10_min_sv", "rho_cond_vs_dropped_rows", "rho_cond_vs_cavity_frac", "rho_cond_vs_n_holes"]
    y = np.arange(len(labels))[::-1]
    ax.barh(y + 0.17, [rp[c] for c in cols], 0.32, color=C_BLUE, label=f"Public ({int(rp['n_solves'])} solves)")
    ax.barh(y - 0.17, [ri[c] for c in cols], 0.32, color=C_GRAY, alpha=0.75, label=f"Internal* ({int(ri['n_solves'])} solves)")
    ax.axvline(0.0, color="#334155", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.set_xlabel("Spearman $\\rho$ with $\\log_{10}(\\mathrm{cond}(S))$")
    ax.set_title("a  Drivers of Schur-complement conditioning")
    ax.legend(frameon=False, loc="lower left", fontsize=6.0)

    ax = axes[0, 1]
    solvers = [("superlu_schur", "SuperLU\nSchur"), ("ldl_schur", "$LDL^\\top$\nSchur"), ("schur_iter_refine", "Schur + iter.\nrefine")]
    sx = np.arange(len(solvers))
    sub = kkt[kkt["scope"] == "public_all"].set_index("schur_solver")
    p_max = [sub.loc[s, "primal_max"] for s, _ in solvers]
    st_max = [sub.loc[s, "stationarity_max"] for s, _ in solvers]
    ratio = p_max[0] / max(p_max[2], 1e-30)
    ax.bar(sx - 0.18, p_max, 0.34, color=C_BLUE, label="Max primal residual")
    ax.bar(sx + 0.18, st_max, 0.34, color=C_TEAL, label="Max KKT stationarity")
    ax.set_yscale("log")
    ax.set_xticks(sx)
    ax.set_xticklabels([l for _, l in solvers], fontsize=6.7)
    ax.set_ylabel("Worst-case residual (log scale)")
    ax.set_ylim(1e-16, 1e-12)
    ax.set_title(f"b  Schur solver accuracy ({ratio:.0f}$\\times$ primal drop)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0)

    # (c) Beyond-4-pathway RMSE incl. SVG50-PCA16!
    ax = axes[1, 0]
    cohs = ["Public_Verified_Visium_Cancer", "HEST_Xenium_Cancer", "GSE300147_HNSCC"]
    reps = [
        ("pathways_4", "4 pw", C_GRAY),
        ("svg50_pca8", "SVG50-PCA8", C_BLUE),
        ("svg50_pca16", "SVG50-PCA16", "#0284c7"),
        ("svg200_pca8", "SVG200-PCA8", C_TEAL),
        ("svg200_nmf8", "SVG200-NMF8", C_ORANGE),
        ("svg200_pca16", "SVG200-PCA16", C_PURPLE),
    ]
    cx = np.arange(len(cohs))
    bw = 0.13
    for i, (rep, lbl, col) in enumerate(reps):
        vals = [float(pe[(pe["cohort"] == c) & (pe["representation"] == rep)]["rmse_mean"].iloc[0]) for c in cohs]
        ax.bar(cx + (i - 2.5) * bw, vals, bw, color=col, label=lbl)
    ax.set_xticks(cx)
    ax.set_xticklabels([_cohort_short(c) for c in cohs], fontsize=6.6)
    ax.set_ylabel("Held-out spatial-block RMSE")
    ax.set_ylim(0.65, 1.09)
    ax.set_title("c  Beyond-4-pathway representation expansion")
    ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=5.3)

    # (d) Unified real-cohort net Delta_R (5,000-resample donor bootstrap 95% CI)
    ax = axes[1, 1]
    u_order = ["Public_Verified_Visium_Cancer", "HEST_Xenium_Cancer", "GSE300147_HNSCC", "Internal_Kidney_INT1-24"]
    u_map = uni.set_index("cohort")
    y = np.arange(len(u_order))[::-1]
    for yi, c in zip(y, u_order):
        r = u_map.loc[c]
        col = C_GRAY if "Internal" in c else C_BLUE
        ax.errorbar(
            r["net_delta_R_mean"], yi,
            xerr=[[r["net_delta_R_mean"] - r["net_dr_ci_lo"]], [r["net_dr_ci_hi"] - r["net_delta_R_mean"]]],
            fmt="o", color=col, ecolor=col, elinewidth=1.3, capsize=3, ms=5,
        )
        ax.text(0.011, yi, f"p={r['net_dr_wilcoxon_p']:.2f}", va="center", ha="left", fontsize=6.3, color=C_DARK)
    ax.axvline(0.0, color=C_RED, ls="--", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(["Public Visium (n=22)", "HEST Xenium (n=11)", "GSE300147 (n=10)", "Internal kidney* (n=23)"], fontsize=6.4)
    ax.set_xlabel("Paired net $\\Delta_R$ (cand. $-$ ctrl., 95% boot. CI)")
    ax.set_xlim(-0.024, 0.024)
    ax.set_title("d  Unified real-data KKT necessity (all null)")

    fig.text(0.01, -0.01, "*Internal kidney cohort (23/24 loaded; one slide failed triangulation) is non-redistributable and shown separately.", fontsize=6.1, color=C_GRAY)
    plt.tight_layout(h_pad=1.7, w_pad=1.6)
    fig.savefig(OUT_DIR / "fig3_kkt_and_pathway_expansion.pdf")
    plt.close(fig)


def make_fig4() -> None:
    pb = pd.read_csv(ROOT / "results/submission/baselines/peer_baselines_summary.csv")
    fn = pd.read_csv(ROOT / "results/submission/baselines/peer_baselines_fair_null.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4))
    cohs = ["Public_Verified_Visium_Cancer", "HEST_Xenium_Cancer", "GSE300147_HNSCC"]
    cx = np.arange(len(cohs))

    ax = axes[0, 0]
    m_rmse = [
        ("HiBSO_L1_GCIE", "HiBSO-L1 (ind.)", C_BLUE, False),
        ("fdaPDE", "fdaPDE 1.1.26 (ind.)", C_TEAL, False),
        ("stagate", "STAGATE 1.0.0 (transd.)", C_ORANGE, True),
        ("graphst", "GraphST 1.1.1 (transd.)", C_RED, True),
    ]
    bw = 0.19
    for i, (m, lbl, col, hatch) in enumerate(m_rmse):
        vals = [float(pb[(pb["cohort"] == c) & (pb["method"] == m)]["rmse_mean"].iloc[0]) for c in cohs]
        ax.bar(cx + (i - 1.5) * bw, vals, bw, color=col, alpha=0.55 if hatch else 0.92, hatch="///" if hatch else None, edgecolor="white", label=lbl)
    ax.set_xticks(cx)
    ax.set_xticklabels([_cohort_short(c) for c in cohs], fontsize=6.6)
    ax.set_ylabel("Mean RMSE")
    ax.set_ylim(0, 1.25)
    ax.set_title("a  RMSE: inductive vs transductive* models")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=5.6)

    ax = axes[0, 1]
    m_geo = [
        ("HiBSO_L1_raw_J0", "HiBSO raw $J_0$", C_DARK),
        ("HiBSO_L1_GCIE", "HiBSO GCIE", C_BLUE),
        ("fdaPDE", "fdaPDE", C_TEAL),
        ("stagate", "STAGATE", C_ORANGE),
        ("graphst", "GraphST", C_RED),
        ("spagcn", "SpaGCN", C_PURPLE),
    ]
    bw = 0.13
    for i, (m, lbl, col) in enumerate(m_geo):
        vals = [float(pb[(pb["cohort"] == c) & (pb["method"] == m)]["lopo_rho_geom"].iloc[0]) for c in cohs]
        ax.bar(cx + (i - 2.5) * bw, vals, bw, color=col, label=lbl)
    ax.axhline(0.0, color="#334155", lw=0.7)
    ax.set_xticks(cx)
    ax.set_xticklabels([_cohort_short(c) for c in cohs], fontsize=6.6)
    ax.set_ylabel("LOPO geometry Spearman $\\rho_{\\mathrm{geom}}$")
    ax.set_ylim(-0.15, 0.72)
    ax.set_title("b  Unseen-patient geometry confounding")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=5.5)

    # (c) Fair smooth-GP null comparison incl. silhouette k>=1 gate & calibrated kNN gradient!
    ax = axes[1, 0]
    fn_rows = [
        ("HiBSO-L1 (calibrated null)", float(fn[(fn["method"] == "HiBSO-L1")]["spurious_rate"].iloc[0]), C_BLUE),
        ("Local kNN grad. (same null)", float(fn[(fn["method"] == "Local kNN gradient")]["spurious_rate"].iloc[0]), C_TEAL),
        ("fdaPDE (uncal. top grad.)", float(fn[(fn["method"] == "fdaPDE 1.1.26")]["spurious_rate"].iloc[0]), "#0d9488"),
        ("STAGATE (sil. $k\\geq 1$ gate)", float(fn[(fn["method"] == "stagate") & (fn["protocol"] == "silhouette_k1_gate_0p40")]["spurious_rate"].iloc[0]), C_ORANGE),
        ("GraphST (sil. $k\\geq 1$ gate)", float(fn[(fn["method"] == "graphst") & (fn["protocol"] == "silhouette_k1_gate_0p40")]["spurious_rate"].iloc[0]), C_RED),
        ("SpaGCN (sil. $k\\geq 1$ gate)", float(fn[(fn["method"] == "spagcn") & (fn["protocol"] == "silhouette_k1_gate_0p40")]["spurious_rate"].iloc[0]), C_PURPLE),
        ("Tessera (tessellation*)", float(fn[(fn["method"] == "Tessera 0.1.13")]["spurious_rate"].iloc[0]), C_GRAY),
    ]
    y = np.arange(len(fn_rows))
    ax.barh(y, [r[1] for r in fn_rows], color=[r[2] for r in fn_rows], height=0.62)
    for i, (_, val, _) in enumerate(fn_rows):
        ax.text(val + 0.02, i, f"{val:.2f}", va="center", fontsize=6.4, color=C_DARK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in fn_rows], fontsize=6.0)
    ax.set_xlabel("Spurious boundary rate ($R=20$; Tessera $R=10$)")
    ax.set_xlim(0, 1.18)
    ax.set_title("c  Fair three-cavity smooth-GP null")

    ax = axes[1, 1]
    m_rt = [
        ("HiBSO_L1_GCIE", "HiBSO+GCIE", C_BLUE),
        ("fdaPDE", "fdaPDE", C_TEAL),
        ("stagate", "STAGATE", C_ORANGE),
        ("graphst", "GraphST", C_RED),
        ("spagcn", "SpaGCN", C_PURPLE),
    ]
    bw = 0.16
    for i, (m, lbl, col) in enumerate(m_rt):
        vals = [float(pb[(pb["cohort"] == c) & (pb["method"] == m)]["runtime_s_median"].iloc[0]) for c in cohs]
        ax.bar(cx + (i - 2) * bw, vals, bw, color=col, label=lbl)
    ax.set_yscale("log")
    ax.set_xticks(cx)
    ax.set_xticklabels([_cohort_short(c) for c in cohs], fontsize=6.6)
    ax.set_ylabel("Median runtime per slide (s)")
    ax.set_ylim(0.05, 45)
    ax.set_title("d  Per-slide runtime (Tessera: 0.81–1.65 s)")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=5.6)

    fig.text(0.01, -0.01, "*Transductive autoencoders include test features at inference. Tessera is a spatial tessellation algorithm, not a discontinuity hypothesis test.", fontsize=5.9, color=C_GRAY)
    plt.tight_layout(h_pad=1.7, w_pad=2.1)
    fig.savefig(OUT_DIR / "fig4_peer_baselines.pdf")
    plt.close(fig)


def make_fig6(reg: dict) -> None:
    par = pd.read_csv(ROOT / "results/submission/type3_matched_budget_pareto.csv")
    pub = reg["public_cohorts"]
    priv = reg["internal_non_redistributable"]

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))

    cont_style = [
        ("HiBSO_Z_GCIE", "HiBSO $Z_{\\mathrm{GCIE}}$", C_BLUE, "-", "o"),
        ("HiBSO_raw_J0", "HiBSO raw $J_0$", "#60a5fa", "--", "s"),
        ("fdaPDE", "fdaPDE 1.1.26", C_TEAL, "-.", "^"),
        ("TV_lagged", "TV-lagged", C_GRAY, ":", "v"),
    ]
    disc_style = [
        ("HiBSO_cluster_FWER05", "HiBSO cFWER", "#0f172a", "*"),
        ("stagate", "STAGATE", C_ORANGE, "D"),
        ("graphst", "GraphST", C_RED, "P"),
        ("spagcn", "SpaGCN", C_PURPLE, "X"),
        ("Tessera", "Tessera", "#b45309", "h"),
    ]

    panels = [
        (axes[0, 0], "10x_Visium_BRCA1_major", "a  Type 3a: Visium BRCA1 (8 FOVs)"),
        (axes[0, 1], "10x_VisiumHD_CRC_P2", "b  Type 3c: Visium HD CRC P2 (7 FOVs)"),
        (axes[1, 0], "10x_Xenium_BRCA_Rep1", "c  Type 3b: Xenium BRCA Rep1 (6 FOVs)"),
    ]
    for ax, coh, ttl in panels:
        sub = par[par["cohort"] == coh]
        for m, lbl, col, ls, mk in cont_style:
            ms = sub[(sub["method"] == m) & (sub["budget_frac"].notna())].sort_values("hom_interior_far")
            if len(ms):
                ax.plot(ms["hom_interior_far"], ms["f1_1p0ell"], ls=ls, marker=mk, ms=3.5, lw=1.35, color=col, label=lbl)
        for m, lbl, col, mk in disc_style:
            md = sub[(sub["method"] == m) & (sub["budget_frac"].isna())]
            if len(md):
                r = md.iloc[0]
                sz = 65 if mk == "*" else 42
                ax.scatter([r["hom_interior_far"]], [r["f1_1p0ell"]], s=sz, marker=mk, color=col, edgecolor="white", lw=0.5, zorder=5, label=lbl)
        ax.set_xlabel("Homogeneous-interior FAR (lower is better)")
        ax.set_ylabel("Boundary F1 @ $1.0\\ell$")
        ax.set_title(ttl)
        if coh == "10x_Visium_BRCA1_major":
            ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=5.1)
        elif coh == "10x_VisiumHD_CRC_P2":
            ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=5.0)
        else:
            ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=5.0)

    # (d) Six-arm proper Winkler score
    ax = axes[1, 1]
    cal_order = [
        ("Public_Verified_Visium_Cancer", pub),
        ("HEST_Xenium_Cancer", pub),
        ("GSE300147_HNSCC", pub),
        ("HEST_Healthy_Visium", pub),
        ("Internal_Kidney_INT1-24", priv),
    ]
    cal_methods = [
        ("raw_gaussian", "Raw Gaussian", C_RED),
        ("global_homoscedastic_sc", "Global SC", C_BLUE),
        ("locally_weighted_sc", "Local-wt SC", C_TEAL),
        ("spatial_block_sc", "Block SC", C_ORANGE),
        ("lscp_icml2026", "LSCP", C_PURPLE),
        ("patient_grouped_sc", "Patient-grp SC", C_GRAY),
    ]
    cx = np.arange(len(cal_order))
    bw = 0.13
    for i, (m, lbl, col) in enumerate(cal_methods):
        vals = [
            [x for x in src["spatial_calibration_6arm"] if x["cohort"] == c and x["method"] == m][0]["winkler_mean"]
            for c, src in cal_order
        ]
        ax.bar(cx + (i - 2.5) * bw, vals, bw, color=col, label=lbl)
    ax.axvline(3.5, color="#94a3b8", ls="--", lw=0.8)
    ax.set_xticks(cx)
    ax.set_xticklabels(["Pub. Visium\n(n=22)", "HEST Xen.\n(n=11)", "GSE300147\n(n=10)", "Healthy\n(n=16)", "Internal*\n(n=24)"], fontsize=5.8)
    ax.set_ylabel("Winkler score (lower is better)")
    ax.set_ylim(3.0, 7.2)
    ax.set_title("d  Six-arm proper Winkler score ($\\alpha=0.10$)")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=5.2)

    fig.text(0.01, -0.01, "Type 3a: manual H&E pathology (SEDR); Type 3b: expression-derived compartments; Type 3c: pathologist-assisted H&E + marker-informed. Curves span 1%–25% budgets. *Internal separate.", fontsize=5.5, color=C_GRAY)
    plt.tight_layout(h_pad=1.7, w_pad=1.6)
    fig.savefig(OUT_DIR / "fig6_type3_fov_and_calibration.pdf")
    plt.close(fig)


def make_ed_figs(reg: dict) -> None:
    nd = pd.read_csv(ROOT / "results/submission/cohort_n_distribution.csv")
    pub = reg["public_cohorts"]
    priv = reg["internal_non_redistributable"]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    ax = axes[0]
    cats = reg["cohort_reconciliation_totals"]["category_counts"]
    labels = [
        ("primary_public_verified_visium_cancer", "Public Visium cancer", C_BLUE),
        ("primary_hest_xenium_cancer", "HEST Xenium cancer", C_TEAL),
        ("primary_gse300147_hnscc_patient_primary", "GSE300147 primary", C_ORANGE),
        ("technical_replicate_gse300147_hnscc", "GSE300147 tech. repl.", "#f59e0b"),
        ("calibration_only_healthy_visium", "Healthy Visium (cal.)", C_PURPLE),
        ("analyzed_unverified_visium_cancer", "Unverified Visium", C_GRAY),
        ("separate_internal_kidney_cancer", "Internal kidney*", "#334155"),
        ("analyzed_out_of_cohort_ameloblastoma", "Ameloblastoma (out)", "#94a3b8"),
        ("excluded_duplicate_sha256", "Excluded: duplicate", C_RED),
        ("excluded_unverified_healthy_heart", "Excluded: unv. heart", "#e11d48"),
    ]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, [cats[k] for k, _, _ in labels], color=[c for _, _, c in labels], height=0.66)
    for yi, (k, _, _) in zip(y, labels):
        ax.text(cats[k] + 0.4, yi, str(cats[k]), va="center", fontsize=6.4, color=C_DARK)
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l, _ in labels], fontsize=6.4)
    ax.set_xlabel("Downloaded profiles (total = 120; 118 analyzed)")
    ax.set_xlim(0, 32)
    ax.set_title("a  Complete 120-profile cohort reconciliation")

    ax = axes[1]
    ndl = nd[nd["n_slides_loaded_v51"] > 0].copy().reset_index(drop=True)
    y = np.arange(len(ndl))[::-1]
    ax.barh(y, 100.0 * ndl["N_train_gt_850_frac"], color=C_BLUE, height=0.58)
    for yi, (_, r) in zip(y, ndl.iterrows()):
        ax.text(100.0 * r["N_train_gt_850_frac"] + 1.5, yi, f"{int(r['N_train_gt_850_count'])}/{int(r['n_slides_loaded_v51'])}", va="center", fontsize=6.3)
    lbl_map = {
        "Public_Verified_Visium_Cancer": "Public Visium (n=22)",
        "HEST_Xenium_Cancer": "HEST Xenium (n=11)",
        "GSE300147_HNSCC": "GSE300147 (10 donors,\n17 sections)",
        "Internal_Kidney_INT1-24": "Internal kidney* (23/24)",
        "HEST_Healthy_Visium": "Healthy Visium (n=16)",
    }
    ax.set_yticks(y)
    ax.set_yticklabels([lbl_map.get(c, c) for c in ndl["cohort"]], fontsize=6.1)
    ax.set_xlabel("Slides with $N_{\\mathrm{train}} > 850$ (%)")
    ax.set_xlim(0, 118)
    ax.set_title("b  Real-cohort sample sizes requiring large-$N$ nulls")
    plt.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "ed1_cohort_reconciliation.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    cal_order = [
        ("Public_Verified_Visium_Cancer", pub),
        ("HEST_Xenium_Cancer", pub),
        ("GSE300147_HNSCC", pub),
        ("HEST_Healthy_Visium", pub),
        ("Internal_Kidney_INT1-24", priv),
    ]
    cal_methods = [
        ("raw_gaussian", "Raw Gaussian", C_RED),
        ("global_homoscedastic_sc", "Global SC", C_BLUE),
        ("locally_weighted_sc", "Local-wt SC", C_TEAL),
        ("spatial_block_sc", "Block SC", C_ORANGE),
        ("lscp_icml2026", "LSCP", C_PURPLE),
        ("patient_grouped_sc", "Patient-grp SC", C_GRAY),
    ]
    cx = np.arange(len(cal_order))
    bw = 0.13
    for i, (m, lbl, col) in enumerate(cal_methods):
        vals = [
            [x for x in src["spatial_calibration_6arm"] if x["cohort"] == c and x["method"] == m][0]["worst_decile_cov_mean"]
            for c, src in cal_order
        ]
        ax.bar(cx + (i - 2.5) * bw, vals, bw, color=col, label=lbl)
    ax.axhline(0.90, color="#0f172a", ls="--", lw=0.8)
    ax.axvline(3.5, color="#94a3b8", ls="--", lw=0.8)
    ax.set_xticks(cx)
    ax.set_xticklabels([_cohort_short(c) for c, _ in cal_order], fontsize=6.5)
    ax.set_ylabel("Worst-decile coverage (nominal 0.90)")
    ax.set_ylim(0.40, 1.00)
    ax.set_title("Six-arm worst-decile localized spatial coverage (*internal cohort separate)")
    ax.legend(frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.08), fontsize=6.0)
    fig.savefig(OUT_DIR / "ed2_calibration_worst_decile.pdf")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    make_fig1(reg)
    make_fig2(reg)
    make_fig3(reg)
    make_fig4()
    shutil.copy2(ROOT / "results/submission/figures/fig_type3_pathologist_brca1.pdf", OUT_DIR / "fig5_type3_pathologist_brca1.pdf")
    make_fig6(reg)
    make_ed_figs(reg)
    crc_fig = ROOT / "results/submission/figures/fig_type3_crc_p2_overlay.pdf"
    if crc_fig.exists():
        shutil.copy2(crc_fig, OUT_DIR / "ed3_type3_crc_p2_overlay.pdf")
    print(f"Generated {len(list(OUT_DIR.glob('*.pdf')))} PDF figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
