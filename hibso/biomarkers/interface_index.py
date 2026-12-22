"""Interface regularity indices I_0 and I_1 (descriptive boundary-relaxation summaries).

Definitions
-----------
    I_0 = sum_e ell_e (1 - gamma_e^(0)) / sum_e ell_e
    I_1 = sum_e ell_e (1 - gamma_e^(1)) / sum_e ell_e

Interpretation: length-weighted mean relaxation of value-continuity (I_0) and normal-derivative-continuity
(I_1) penalties on a set of interior edges. These are *statistical/variational descriptors* of the fitted
field, NOT measurements of physical immune-cell impermeability.
"""
from __future__ import annotations

import numpy as np


def interface_regularity_indices(
    g0: np.ndarray,
    g1: np.ndarray,
    ell: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    if mask is not None:
        mask = np.asarray(mask, bool)
        if not mask.any():
            return {"I0": float("nan"), "I1": float("nan"), "total_length": 0.0, "n_edges": 0}
        g0, g1, ell = g0[mask], g1[mask], ell[mask]
    L = float(np.sum(ell))
    if L <= 0:
        return {"I0": float("nan"), "I1": float("nan"), "total_length": 0.0, "n_edges": int(len(ell))}
    i0 = float(np.sum(ell * (1.0 - g0)) / L)
    i1 = float(np.sum(ell * (1.0 - g1)) / L)
    return {
        "I0": i0,
        "I1": i1,
        "I1_minus_I0": float(i1 - i0),  # fraction attributable to C^0 kinks rather than C^{-1} jumps
        "total_length": L,
        "n_edges": int(len(ell)),
    }


def edge_classification_fractions(
    g0: np.ndarray,
    g1: np.ndarray,
    ell: np.ndarray,
    thr: float = 0.5,
) -> dict[str, float]:
    """Length-weighted fraction of interior edges classified as C^{-1}, C^0 (kink), or C^1-like."""
    L = float(np.sum(ell))
    c_m1 = g0 < thr
    c_0 = (~c_m1) & (g1 < thr)
    c_1 = (~c_m1) & (~c_0)
    return {
        "frac_C_minus1": float(np.sum(ell[c_m1]) / L) if L > 0 else float("nan"),
        "frac_C0_kink": float(np.sum(ell[c_0]) / L) if L > 0 else float("nan"),
        "frac_C1_smooth": float(np.sum(ell[c_1]) / L) if L > 0 else float("nan"),
    }

