"""Calibration and uncertainty evaluation helpers."""
from __future__ import annotations

import numpy as np


def calibration_curve(y_true: np.ndarray, mean: np.ndarray, sd: np.ndarray, levels=(0.5, 0.7, 0.8, 0.9, 0.95)) -> list[dict]:
    from scipy.stats import norm

    y = np.asarray(y_true, float).ravel()
    m = np.asarray(mean, float).ravel()
    s = np.asarray(sd, float).ravel()
    ok = np.isfinite(y) & np.isfinite(m) & np.isfinite(s) & (s > 0)
    y, m, s = y[ok], m[ok], s[ok]
    rows = []
    for lv in levels:
        z = norm.ppf(0.5 + lv / 2.0)
        cov = float(np.mean(np.abs(y - m) <= z * s))
        w = float(np.mean(2.0 * z * s))
        rows.append(dict(nominal=float(lv), empirical=cov, error=float(cov - lv), mean_width=w, n=int(len(y))))
    return rows

