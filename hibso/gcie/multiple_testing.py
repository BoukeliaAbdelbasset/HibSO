"""Multiple-testing utilities, exact Monte Carlo CIs & BY resolution analysis (HiBSO v5.1)."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

from ..interface_inference.multiple_testing import (
    benjamini_hochberg,
    benjamini_yekutieli,
    max_stat_fwer_p,
)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval for k successes in n trials."""
    assert 0 <= k <= n and n > 0
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def empirical_p_with_ci(exceed_count: np.ndarray, n_surrogates: int, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact finite-sample upper-tail permutation p-value plus Monte Carlo Clopper-Pearson 95% CI."""
    k = np.asarray(exceed_count, dtype=np.int64)
    p = (1.0 + k) / (n_surrogates + 1.0)
    ci_lo = np.empty_like(p, dtype=np.float64)
    ci_hi = np.empty_like(p, dtype=np.float64)
    for i, ki in enumerate(k):
        # CI on the true exceedance probability using exact binomial bounds on (k+1)/(B+1)
        lo, hi = clopper_pearson_ci(int(min(ki + 1, n_surrogates + 1)), n_surrogates + 1, alpha=alpha)
        ci_lo[i] = lo
        ci_hi[i] = hi
    return p, ci_lo, ci_hi


def by_min_surrogates_required(n_edges: int, q: float = 0.10, rank_k: int = 1) -> dict[str, float]:
    """Compute exact minimum B required for edge-level Benjamini-Yekutieli to reject at rank_k.

    BY rejects hypothesis (k) if p_(k) <= (k / (m * c(m))) * q.
    Since p_min = 1 / (B + 1), rejecting at rank_k strictly requires:
        B >= ceil(m * c(m) / (k * q)) - 1.
    """
    m = int(n_edges)
    assert m >= 1 and rank_k >= 1 and 0.0 < q < 1.0
    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    thresh = (rank_k / (m * c_m)) * q
    b_min = int(np.ceil(1.0 / thresh) - 1)
    return {
        "n_edges": float(m),
        "q_target": float(q),
        "rank_k": float(rank_k),
        "harmonic_c_m": c_m,
        "by_threshold_p": float(thresh),
        "min_surrogates_B": float(b_min),
    }


__all__ = [
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "max_stat_fwer_p",
    "clopper_pearson_ci",
    "empirical_p_with_ci",
    "by_min_surrogates_required",
]

