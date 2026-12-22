"""Unified HiBSO-IE explainability package (v4 + v5 exact KKT & three-type attribution)."""
from __future__ import annotations

import numpy as np

from ..models.hibso_l1 import HiBSOL1Fit
from .attribution_groups import compute_group_attribution
from .biological_attribution import audit_gene_set_overlap, compute_three_type_biological_attribution
from .counterfactual_interface import (
    compute_counterfactual_necessity,
    evaluate_deletion_insertion,
    evaluate_randomization_checks,
)
from .edge_evidence import HiBSOExplanation, compute_edge_evidence
from .edge_stability import compute_interface_stability
from .hard_constraint_solver import KKTSolution, fit_constrained_hibso_l1, solve_kkt_equality
from .rao_score import RaoLMResult, compute_rao_lm_test
from .interface_uncertainty import compute_separated_uncertainty
from .matched_controls import generate_matched_control_regions
from .region_counterfactual import evaluate_region_counterfactuals


def explain_model(
    fit: HiBSOL1Fit,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    Y_val: np.ndarray | None = None,
    n_boot: int = 12,
    n_top_cf: int = 25,
    n_ctrl_cf: int = 25,
    top_frac: float = 0.08,
    channel_names: list[str] | None = None,
    groups: dict[str, list[str]] | None = None,
    seed: int = 0,
    dataset: str = "",
    sample: str = "",
    cohort: str = "",
) -> HiBSOExplanation:
    """One-call native HiBSO-IE explanation pipeline returning separated evidence tables."""
    ev_df = compute_edge_evidence(fit, X_train, Y_train, dataset=dataset, sample=sample, cohort=cohort)
    stab_df, stab_sum = compute_interface_stability(
        fit, X_train, Y_train, n_boot=n_boot, top_frac=top_frac, seed=seed, dataset=dataset, sample=sample
    )
    unc_df = compute_separated_uncertainty(ev_df, stab_df)

    if X_val is not None and Y_val is not None and len(X_val) > 0:
        cf_df = compute_counterfactual_necessity(
            fit, X_val, Y_val, n_top=n_top_cf, n_control=n_ctrl_cf, seed=seed, dataset=dataset, sample=sample
        )
        di_df = evaluate_deletion_insertion(fit, X_val, Y_val)
        faith = {"deletion_insertion": di_df}
    else:
        import pandas as pd
        cf_df = pd.DataFrame()
        faith = {}

    grp_df = None
    if groups is not None or channel_names is not None:
        top_edges = np.argsort(fit.J0)[::-1][: max(1, int(round(top_frac * fit.ops.n_edges)))]
        grp_df = compute_group_attribution(
            fit, channel_names=channel_names, groups=groups, edge_indices=top_edges, dataset=dataset, sample=sample
        )

    return HiBSOExplanation(
        edge_evidence=ev_df,
        counterfactual_effects=cf_df,
        interface_stability=stab_df,
        interface_uncertainty=unc_df,
        group_attribution=grp_df,
        faithfulness=faith,
        metadata={"stability_summary": stab_sum, "dataset": dataset, "sample": sample, "cohort": cohort},
    )


__all__ = [
    "HiBSOExplanation",
    "compute_edge_evidence",
    "compute_counterfactual_necessity",
    "compute_interface_stability",
    "compute_separated_uncertainty",
    "compute_group_attribution",
    "evaluate_deletion_insertion",
    "evaluate_randomization_checks",
    "explain_model",
    "KKTSolution",
    "solve_kkt_equality",
    "RaoLMResult",
    "compute_rao_lm_test",
    "fit_constrained_hibso_l1",
    "evaluate_region_counterfactuals",
    "generate_matched_control_regions",
    "audit_gene_set_overlap",
    "compute_three_type_biological_attribution",
]
