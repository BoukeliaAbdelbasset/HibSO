"""Spatial baseline registry and common interface.

Every baseline implements ``SpatialBaseline`` so benchmarks run under identical splits,
normalised coordinates (sqrt(domain area) ~ 1), and observation budgets.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np


class SpatialBaseline:
    name: str = "base"
    default_grid: dict[str, list[Any]] = {}

    def __init__(self, **hyper: Any):
        self.hyper = dict(hyper)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        mesh=None,
        seed: int = 0,
        budget: dict | None = None,
    ) -> "SpatialBaseline":
        raise NotImplementedError

    def predict(self, Xq: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_select(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        mesh=None,
        seed: int = 0,
        grid: dict | None = None,
        k_folds: int = 3,
        n_blocks: int = 12,
        budget: dict | None = None,
    ) -> "SpatialBaseline":
        """Pick hyperparameters via K-fold spatial-block CV on training data only, then refit."""
        from ..evaluation.spatial import grid_select, kfold_blocked

        g = self.default_grid if grid is None else grid
        if not g:
            return self.fit(X, Y, mesh=mesh, seed=seed, budget=budget)
        Y2 = Y[:, None] if Y.ndim == 1 else Y
        folds = kfold_blocked(X, k=k_folds, n_blocks=max(n_blocks, k_folds * 2), seed=seed)

        def score(params: dict) -> float:
            errs = []
            for tr, va in folds:
                m = make_baseline(self.name, **{**self.hyper, **params})
                m.fit(X[tr], Y2[tr], mesh=mesh, seed=seed, budget=budget)
                pred = m.predict(X[va])
                ok = np.all(np.isfinite(pred), axis=1)
                if not ok.any():
                    return float("inf")
                errs.append(float(np.mean((pred[ok] - Y2[va][ok]) ** 2)))
            return float(np.mean(errs))

        cv = grid_select(score, g)
        self.hyper.update(cv.best)
        self.cv_result_ = cv
        return self.fit(X, Y2, mesh=mesh, seed=seed, budget=budget)


REGISTRY: dict[str, Callable[..., SpatialBaseline]] = {}


def register(name: str):
    def deco(cls):
        REGISTRY[name] = cls
        cls.name = name
        return cls

    return deco


def make_baseline(name: str, **kw: Any) -> SpatialBaseline:
    _ensure_loaded()
    if name not in REGISTRY:
        raise KeyError(f"Unknown baseline '{name}'. Available: {sorted(REGISTRY)}")
    return REGISTRY[name](**kw)


def list_baselines() -> list[str]:
    _ensure_loaded()
    return sorted(REGISTRY)


_LOADED = False


def _ensure_loaded() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from . import spline_baselines  # noqa: F401
    from . import fem_baselines  # noqa: F401
    from . import neural_fields  # noqa: F401
    from . import graph_baselines  # noqa: F401

