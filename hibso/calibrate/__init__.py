"""Model-agnostic calibration and cavity-deconfounding wrapper for spatial boundary detectors."""
from __future__ import annotations

from .hibso_calibrate import HiBSOCalibrate, HiBSOCalibrateResult, project_labels_to_edges, project_embeddings_to_edges

__all__ = [
    "HiBSOCalibrate",
    "HiBSOCalibrateResult",
    "project_labels_to_edges",
    "project_embeddings_to_edges",
]

