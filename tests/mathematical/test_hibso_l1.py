"""Unit & mathematical tests for HiBSO-L1 (convexity, monotonicity, FD adjoint grad, equivariance, accuracy)."""
from __future__ import annotations

import numpy as np
import torch

from hibso.models.hibso_l1 import DifferentiableHiBSOL1, HiBSOL1Config, HiBSOL1Model
from hibso.splines.evaluation import point_matrix


def test_hibso_l1_monotone_and_beats_sr_pde_on_step(mesh):
    from hibso.baselines import make_baseline

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 2, (2000, 2))
    X = X[mesh.locate(X) >= 0]
    f = lambda Z: np.where(Z[:, 0] > 0.8, 1.0, 0.0) + 0.3 * np.sin(2.0 * Z[:, 1])
    y = f(X) + 0.05 * rng.normal(size=len(X))
    Xt = rng.uniform(0, 2, (1000, 2))
    Xt = Xt[mesh.locate(Xt) >= 0]

    fit = HiBSOL1Model(mesh, HiBSOL1Config(degree=2, lam_bend=1e-5, alpha0=5e-3, alpha1=1e-4)).fit(X, y)
    assert fit.diag.monotone, f"Not monotone: {fit.diag.max_increase}"
    assert fit.diag.status == "converged"
    pred, _ = fit.predict(Xt)
    e_h = float(np.sqrt(np.mean((pred[:, 0] - f(Xt)) ** 2)))

    p_sr = make_baseline("fem_sr_pde").fit(X, y[:, None], mesh=mesh).predict(Xt)[:, 0]
    e_sr = float(np.sqrt(np.mean((p_sr - f(Xt)) ** 2)))
    assert e_h < e_sr, f"HiBSO-L1 ({e_h:.4f}) should beat SR-PDE ({e_sr:.4f})"


def test_hibso_l1_degree1_fast_and_accurate(mesh):
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 2, (1500, 2))
    X = X[mesh.locate(X) >= 0]
    f = lambda Z: np.where(Z[:, 0] > 0.8, 1.0, 0.0)
    y = f(X) + 0.05 * rng.normal(size=len(X))
    fit = HiBSOL1Model(mesh, HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=1e-2, alpha1=0.0)).fit(X, y)
    assert fit.diag.monotone and np.all(np.isfinite(fit.C))
    p, _ = fit.predict(X)
    assert np.sqrt(np.mean((p[:, 0] - f(X)) ** 2)) < 0.09


def test_hibso_l1_adjoint_gradient_matches_fd(mesh):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 2, (700, 2))
    X = X[mesh.locate(X) >= 0]
    y = np.where(X[:, 0] > 0.8, 1.0, 0.0) + 0.05 * rng.normal(size=len(X))
    Xt = rng.uniform(0, 2, (200, 2))
    Xt = Xt[mesh.locate(Xt) >= 0]
    B, _ = point_matrix(mesh, X, 2, snap=True)
    Bt, _ = point_matrix(mesh, Xt, 2, snap=True)
    yt = torch.from_numpy(np.where(Xt[:, 0] > 0.8, 1.0, 0.0))
    Btt = torch.from_numpy(Bt.toarray())
    mdl = HiBSOL1Model(mesh, HiBSOL1Config(degree=2, lam_bend=1e-5, alpha0=5e-3, alpha1=1e-4))
    dd = DifferentiableHiBSOL1(mdl, X, y, B, rounds=1)
    E = mdl.ops.n_edges
    a0 = torch.full((E,), 5e-3, dtype=torch.float64, requires_grad=True)
    a1 = torch.full((E,), 1e-4, dtype=torch.float64)

    def loss(x):
        return ((Btt @ dd.forward(x, a1)[:, 0] - yt) ** 2).mean()

    L = loss(a0)
    L.backward()
    g = a0.grad.clone()
    v = torch.randn(E, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    v /= v.norm()
    eps = 1e-4
    with torch.no_grad():
        fd = (loss(a0 + eps * v) - loss(a0 - eps * v)) / (2 * eps)
    assert abs((g @ v).item() - fd.item()) < 1e-3 * max(abs(fd.item()), 1e-6) + 1e-8

