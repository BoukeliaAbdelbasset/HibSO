"""HiBSO v5.1 Geometry-Conditioned Interface Evidence (GCIE) & cluster-FWER inference."""
from .cluster_inference import (
    compute_global_cluster_p,
    compute_loo_z_matrix,
    run_cluster_permutation_inference,
    standardize_obs_and_loo,
)
from .empirical_null import compute_gcie_full
from .v7_calibration import (
    CalibrationAwareInterfaceResult,
    compute_applicability_diagnostics,
    run_refit_parametric_bootstrap,
    run_selective_adaptive_refit,
)
from .tfce_ebh import bh_reject, by_reject, compute_mesh_tfce, ebh_reject, run_mesh_tfce_and_ebh
from .conformal_abstain import ConformalAbstainer, compute_v8_gof_axes
from .geometry_diagnostics import (
    audit_mechanical_correlation_stages,
    evaluate_cross_patient_geometry,
    evaluate_geometry_three_models_cv,
    fit_predict_geometry_models,
)
from .multiple_testing import (
    benjamini_hochberg,
    benjamini_yekutieli,
    by_min_surrogates_required,
    clopper_pearson_ci,
    empirical_p_with_ci,
    max_stat_fwer_p,
)

__all__ = [
    "compute_gcie_full",
    "compute_loo_z_matrix",
    "standardize_obs_and_loo",
    "run_cluster_permutation_inference",
    "compute_global_cluster_p",
    "fit_predict_geometry_models",
    "evaluate_geometry_three_models_cv",
    "evaluate_cross_patient_geometry",
    "audit_mechanical_correlation_stages",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "by_min_surrogates_required",
    "clopper_pearson_ci",
    "empirical_p_with_ci",
    "max_stat_fwer_p",
    "CalibrationAwareInterfaceResult",
    "compute_applicability_diagnostics",
    "run_refit_parametric_bootstrap",
    "run_selective_adaptive_refit",
    "compute_mesh_tfce",
    "bh_reject",
    "by_reject",
    "ebh_reject",
    "run_mesh_tfce_and_ebh",
    "ConformalAbstainer",
    "compute_v8_gof_axes",
]

