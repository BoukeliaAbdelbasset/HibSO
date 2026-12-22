"""Locally weighted split-conformal predictive calibration for HiBSO v3.

MATH_SPEC
---------
Given calibration observations (y_cal, mu_cal, sd_cal) from a held-out calibration
partition (spatial blocks or calibration patients) and test predictions (mu_test, sd_test):

    s_i = |y_i - mu_cal_i| / max(sd_cal_i, eps)

For target miscoverage alpha in (0, 1), the finite-sample conformal quantile is:

    q_hat = Quantile_{(1-alpha)(1 + 1/n_cal)}({s_i}_{i=1}^{n_cal})

producing calibrated test intervals:

    [mu_test_j - q_hat * sd_test_j,  mu_test_j + q_hat * sd_test_j].

Under exchangeability between calibration and test units, P(y_test in interval) >= 1 - alpha.
Note: on spatially autocorrelated fields, spatial-block exchangeability is approximate; we
therefore always report *empirical* coverage alongside CRPS and Winkler interval score.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    """Closed-form Continuous Ranked Probability Score for Gaussian predictive distributions."""
    y, mu, sd = np.asarray(y, float), np.asarray(mu, float), np.asarray(sd, float)
    ok = np.isfinite(y) & np.isfinite(mu) & np.isfinite(sd) & (sd > 0)
    if not ok.any():
        return float("nan")
    z = (y[ok] - mu[ok]) / sd[ok]
    return float(np.mean(sd[ok] * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))))


def winkler_interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.10) -> float:
    """Proper Winkler Interval Score (lower is better; penalizes width and miscoverage)."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return float("nan")
    y, lo, hi = y[ok], lo[ok], hi[ok]
    return float(np.mean((hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)))


def conformalize_intervals(
    y_cal: np.ndarray,
    mu_cal: np.ndarray,
    sd_cal: np.ndarray,
    mu_test: np.ndarray,
    sd_test: np.ndarray,
    alpha: float = 0.10,
    eps: float = 1e-6,
) -> dict[str, np.ndarray | float]:
    """Compute locally weighted split-conformal predictive intervals at level 1 - alpha."""
    assert 0.0 < alpha < 1.0
    yc, mc, sc = np.asarray(y_cal, float), np.asarray(mu_cal, float), np.asarray(sd_cal, float)
    mt, st = np.asarray(mu_test, float), np.asarray(sd_test, float)
    ok = np.isfinite(yc) & np.isfinite(mc) & np.isfinite(sc) & (sc > 0)
    assert ok.sum() >= 5, "Need >=5 finite calibration residuals for split-conformal calibration"
    scores = np.abs(yc[ok] - mc[ok]) / np.maximum(sc[ok], eps)
    n = scores.size
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    q_hat = float(np.quantile(scores, q_level, method="higher"))
    half = q_hat * np.maximum(st, eps)
    return {
        "q_hat": q_hat,
        "lo": mt - half,
        "hi": mt + half,
        "half_width": half,
        "n_cal": int(n),
    }


def evaluate_intervals(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, mu: np.ndarray, sd: np.ndarray, alpha: float = 0.10) -> dict[str, float]:
    """Summary metrics for predictive intervals: empirical coverage, width, CRPS, Winkler score."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not ok.any():
        return {"coverage": float("nan"), "width": float("nan"), "crps": float("nan"), "winkler": float("nan")}
    cov = float(np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])))
    wid = float(np.mean(hi[ok] - lo[ok]))
    return {
        "coverage": cov,
        "width": wid,
        "crps": crps_gaussian(y, mu, sd),
        "winkler": winkler_interval_score(y, lo, hi, alpha=alpha),
    }

