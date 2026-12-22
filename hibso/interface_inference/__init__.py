"""Geometry-conditioned interface inference & topological persistence (HiBSO v5)."""
from .geometry_conditioning import GEOM_FEATURE_COLS, evaluate_geometry_only_baseline, extract_edge_geometry_features
from .interface_regions import InterfaceRegion, build_edge_adjacency, extract_interface_regions
from .multiple_testing import benjamini_hochberg, benjamini_yekutieli, max_stat_fwer_p
from .null_calibration import compute_null_calibrated_evidence
from .topological_persistence import compute_edge_persistence

__all__ = [
    "GEOM_FEATURE_COLS",
    "extract_edge_geometry_features",
    "evaluate_geometry_only_baseline",
    "compute_null_calibrated_evidence",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "max_stat_fwer_p",
    "InterfaceRegion",
    "build_edge_adjacency",
    "extract_interface_regions",
    "compute_edge_persistence",
]

