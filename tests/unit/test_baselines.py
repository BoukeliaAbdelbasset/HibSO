"""Unit tests for all registered spatial baselines."""
from __future__ import annotations

import numpy as np
import pytest

from hibso.baselines import list_baselines, make_baseline


def _smooth_fn(X):
    return np.sin(2.0 * X[:, 0]) * np.cos(1.5 * X[:, 1])


def _step_fn(X):
    return np.where(X[:, 0] > 0.8, 1.0, 0.0)


@pytest.mark.parametrize("name", [
    "dasso_smooth", "global_c1", "tps", "local_poly", "linear_interp", "idw", "knn",
    "fem_sr_pde", "ambrosio_tortorelli", "tv_lagged",
    "mlp", "fourier_mlp", "siren",
    "gat_ae_stagate_style", "gcn_ae",
])
def test_baseline_recovers_smooth_field_no_nan(mesh, name):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 2, (700, 2))
    X = X[mesh.locate(X) >= 0]
    Y = _smooth_fn(X)[:, None] + 0.03 * rng.normal(size=(len(X), 1))
    Xq = rng.uniform(0, 2, (150, 2))
    Xq = Xq[mesh.locate(Xq) >= 0]
    yq = _smooth_fn(Xq)[:, None]

    budget = {"epochs": 80, "n_iter": 10}
    m = make_baseline(name)
    m.fit(X, Y, mesh=mesh, seed=0, budget=budget)
    pred = m.predict(Xq)
    assert pred.shape == yq.shape
    assert np.all(np.isfinite(pred)), f"{name} produced non-finite predictions"
    rmse = float(np.sqrt(np.mean((pred - yq) ** 2)))
    assert rmse < 0.35, f"{name} smooth RMSE too high: {rmse:.4f}"


def test_registry_and_determinism(mesh):
    names = list_baselines()
    assert len(names) >= 15
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 2, (300, 2))
    X = X[mesh.locate(X) >= 0]
    Y = _smooth_fn(X)[:, None]
    Xq = X[:30]
    a = make_baseline("fem_sr_pde").fit(X, Y, mesh=mesh, seed=0).predict(Xq)
    b = make_baseline("fem_sr_pde").fit(X, Y, mesh=mesh, seed=0).predict(Xq)
    assert np.array_equal(a, b)


def test_edge_preserving_fem_beats_smooth_at_step(mesh):
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 2, (1200, 2))
    X = X[mesh.locate(X) >= 0]
    Y = _step_fn(X)[:, None] + 0.02 * rng.normal(size=(len(X), 1))
    Xq = rng.uniform(0, 2, (500, 2))
    Xq = Xq[(mesh.locate(Xq) >= 0) & (np.abs(Xq[:, 0] - 0.8) < 0.12)]
    yq = _step_fn(Xq)[:, None]

    p_sm = make_baseline("fem_sr_pde", lam=1e-3).fit(X, Y, mesh=mesh).predict(Xq)
    p_at = make_baseline("ambrosio_tortorelli", alpha=1e-2, beta=1e-3).fit(X, Y, mesh=mesh).predict(Xq)
    p_tv = make_baseline("tv_lagged", alpha=1e-3).fit(X, Y, mesh=mesh).predict(Xq)
    e_sm = np.sqrt(np.mean((p_sm - yq) ** 2))
    e_at = np.sqrt(np.mean((p_at - yq) ** 2))
    e_tv = np.sqrt(np.mean((p_tv - yq) ** 2))
    assert min(e_at, e_tv) < e_sm, f"AT={e_at:.4f}, TV={e_tv:.4f}, smooth={e_sm:.4f}"

