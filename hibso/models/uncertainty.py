"""Uncertainty quantification.

* ``posterior_predictive``: Gaussian-likelihood penalised-LS posterior. With ``f(C) = s r^T r + C^T A_pen C`` the
  Bayesian reading is  y|C ~ N(BC, sigma^2 I), C ~ N(0, sigma^2 s A_pen^-1)  =>  Cov(C|y) = sigma^2 s A^-1 for the
  *fixed-gate* model (A = full normal matrix). The posterior accounts for *fitting* uncertainty at fixed
  gates and noise variance sigma^2; it does not account for uncertainty in the gates, mesh or patient heterogeneity
  (use the bootstrap / blocked-conformal tools below for those).
* ``blocked_conformal_halfwidth``: split-conformal absolute-residual quantile computed on spatially blocked
  calibration folds (finite-sample marginal coverage under exchangeability *of blocks*, not of spots).
* ``bootstrap_gates``: parametric residual bootstrap -> per-edge posterior-like sd / interface frequency.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..optimization.coefficient_solver import SPDFactor


def effective_dof(fit, n_probe: int = 24, seed: int = 0) -> float:
    """tr(s B A^-1 B^T) by Hutchinson (Rademacher probes)."""
    obs, ops = fit.obs, fit.ops
    s = ops.mesh.areas.sum() / obs.N
    fac = SPDFactor(fit.final_matrix, "direct")
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(n_probe):
        z = rng.choice([-1.0, 1.0], size=obs.N)
        v = obs.B.T @ (obs.w * z)
        x, _ = fac.solve(v)
        tot += z @ (obs.B @ x) * s
    return tot / n_probe


def noise_variance(fit, edf: float | None = None) -> np.ndarray:
    obs = fit.obs
    r = obs.Y - obs.B @ fit.C
    rss = np.sum(obs.w[:, None] * r**2, 0)
    edf = effective_dof(fit) if edf is None else edf
    return rss / max(obs.N - edf, 1.0)


def posterior_predictive(fit, X: np.ndarray, sigma2: np.ndarray | None = None, level: float = 0.9):
    """Mean, latent sd and predictive sd/interval at X for the Gaussian model; points outside the mesh -> NaN."""
    from scipy.stats import norm
    from ..splines.evaluation import point_matrix

    B, inside = point_matrix(fit.ops.mesh, X, fit.cfg.degree)
    s = fit.ops.mesh.areas.sum() / fit.obs.N
    if sigma2 is None:
        sigma2 = noise_variance(fit)
    fac = SPDFactor(fit.final_matrix, "direct")
    Phi = B[inside]
    var_unit = np.zeros(Phi.shape[0])
    for a in range(0, Phi.shape[0], 512):
        blk = Phi[a:a + 512]
        Z, _ = fac.solve(blk.T.toarray())
        var_unit[a:a + 512] = np.einsum("ij,ji->i", blk.toarray(), Z)
    mean = np.full((len(X), fit.C.shape[1]), np.nan)
    mean[inside] = Phi @ fit.C
    latent_sd = np.full_like(mean, np.nan)
    latent_sd[inside] = np.sqrt(s * np.outer(var_unit, sigma2))
    pred_sd = np.sqrt(latent_sd**2 + sigma2[None, :])
    z = norm.ppf(0.5 + level / 2)
    return dict(mean=mean, latent_sd=latent_sd, pred_sd=pred_sd, lo=mean - z * pred_sd, hi=mean + z * pred_sd, inside=inside)


def blocked_conformal_halfwidth(cal_residuals: np.ndarray, level: float = 0.9) -> np.ndarray:
    """Per-channel conformal half-width from calibration absolute residuals (n_cal, G)."""
    n = len(cal_residuals)
    q = min(np.ceil((n + 1) * level) / n, 1.0)
    return np.quantile(np.abs(cal_residuals), q, axis=0, method="higher")


def interval_metrics(y, lo, hi, level: float):
    cov = np.mean((y >= lo) & (y <= hi))
    width = np.mean(hi - lo)
    return dict(coverage=float(cov), nominal=level, mean_width=float(width), abs_cov_error=float(abs(cov - level)))


def bootstrap_gates(model, obs, B_fit, n_boot: int = 20, seed: int = 0, **fit_kw):
    """Parametric residual bootstrap of the gates (fit uncertainty of interface locations)."""
    from .observation_models import GaussianObs

    base = model.fit(obs, **fit_kw)
    fitted = obs.B @ base.C
    resid = obs.Y - fitted
    rng = np.random.default_rng(seed)
    g0s = []
    for b in range(n_boot):
        idx = rng.integers(0, obs.N, obs.N)
        yb = fitted + resid[idx]
        fb = model.fit(GaussianObs(obs.B, yb, obs.w), **fit_kw)
        g0s.append(fb.g0)
    G = np.stack(g0s)
    return dict(g0_mean=G.mean(0), g0_sd=G.std(0), p_open=(G < 0.5).mean(0), base=base)
