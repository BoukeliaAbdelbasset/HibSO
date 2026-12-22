"""Multiple-testing adjustments for dependent spatial edge tests (BH, BY, max-stat FWER)."""
from __future__ import annotations

import numpy as np


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg (1995) step-up FDR-adjusted q-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    p_ord = p[order]
    q_ord = p_ord * m / np.arange(1, m + 1, dtype=np.float64)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    q_ord = np.clip(q_ord, 0.0, 1.0)
    q = np.empty_like(p)
    q[order] = q_ord
    return q


def benjamini_yekutieli(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Yekutieli (2001) FDR-adjusted q-values valid under arbitrary dependence."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    order = np.argsort(p)
    p_ord = p[order]
    q_ord = p_ord * (m * c_m) / np.arange(1, m + 1, dtype=np.float64)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    q_ord = np.clip(q_ord, 0.0, 1.0)
    q = np.empty_like(p)
    q[order] = q_ord
    return q


def max_stat_fwer_p(stat_obs: np.ndarray, stat_null_mat: np.ndarray) -> np.ndarray:
    """Step-single max-statistic permutation FWER-adjusted p-values across dependent edges."""
    obs = np.asarray(stat_obs, dtype=np.float64)
    null_mat = np.asarray(stat_null_mat, dtype=np.float64)
    B = null_mat.shape[0]
    null_max = np.max(null_mat, axis=1)  # (B,)
    return (1.0 + np.sum(null_max[:, None] >= obs[None, :], axis=0)) / (B + 1.0)

