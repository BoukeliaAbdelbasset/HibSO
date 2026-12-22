"""Hierarchical / patient-level statistical inference, bootstrap CIs, and multiple-testing correction."""
from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(
    values: np.ndarray,
    stat_fn=np.mean,
    n_boot: int = 10000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Nonparametric bootstrap percentile CI over *independent units* (e.g. patients)."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(point=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    point = float(stat_fn(x))
    if len(x) == 1:
        return dict(point=point, lo=point, hi=point, n=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.array([float(stat_fn(x[i])) for i in idx])
    alpha = 1.0 - level
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return dict(point=point, lo=float(lo), hi=float(hi), se=float(boots.std(ddof=1)), n=int(len(x)))


def paired_comparison(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired comparison (a - b) across patients/cases: bootstrap CI + Wilcoxon signed-rank + paired t-test."""
    xa, xb = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(xa) & np.isfinite(xb)
    d = xa[ok] - xb[ok]
    n = len(d)
    if n < 2:
        return dict(mean_diff=float(d.mean()) if n == 1 else float("nan"), ci_lo=float("nan"), ci_hi=float("nan"),
                    wilcoxon_p=float("nan"), ttest_p=float("nan"), n=int(n))
    ci = bootstrap_ci(d, np.mean, n_boot=n_boot, seed=seed)
    try:
        wp = float(stats.wilcoxon(d, zero_method="wilcox").pvalue) if not np.allclose(d, 0) else 1.0
    except Exception:
        wp = float("nan")
    try:
        tp = float(stats.ttest_1samp(d, 0.0).pvalue)
    except Exception:
        tp = float("nan")
    return dict(
        mean_diff=ci["point"],
        median_diff=float(np.median(d)),
        ci_lo=ci["lo"],
        ci_hi=ci["hi"],
        wilcoxon_p=wp,
        ttest_p=tp,
        frac_a_better=float(np.mean(d < 0)),  # for error metrics (lower is better)
        n=int(n),
    )


def holm_bonferroni(pvals: list[float] | np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (controls family-wise error rate)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(np.where(np.isfinite(p), p, 1.0))
    adj = np.full(m, np.nan)
    running = 0.0
    for rank, idx in enumerate(order):
        if not np.isfinite(p[idx]):
            continue
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def bh_fdr(pvals: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(np.where(np.isfinite(p), p, 1.0))[::-1]
    q = np.full(m, np.nan)
    running = 1.0
    for rank_rev, idx in enumerate(order):
        if not np.isfinite(p[idx]):
            continue
        rank = m - rank_rev
        val = min(1.0, p[idx] * m / rank)
        running = min(running, val)
        q[idx] = running
    return q

