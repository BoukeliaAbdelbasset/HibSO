"""Spline and classical spatial interpolation baselines.

Methods
-------
* ``dasso_smooth``: DASSO broken Bernstein-Bezier spline with fixed gates (``gate_mode='none'``).
* ``global_c1``: Same broken spline with very large C0/C1 penalties approximating a global C1 spline.
* ``tps``: Thin-plate spline via ``scipy.interpolate.RBFInterpolator`` (coordinate-domain; ignores holes).
* ``local_poly``: Local linear/quadratic Gaussian-weighted regression (kNN bandwidth).
* ``linear_interp``: Delaunay linear interpolation with nearest-neighbor fallback outside the convex hull.
* ``idw``: Inverse-distance weighting (Shepard interpolation, kNN).
* ``knn``: Uniform k-nearest-neighbor averaging.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RBFInterpolator
from scipy.spatial import cKDTree

from . import SpatialBaseline, register


def _ensure_2d_y(Y: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, float)
    return Y[:, None] if Y.ndim == 1 else Y


@register("dasso_smooth")
class DassoSmoothBaseline(SpatialBaseline):
    """Global smooth piecewise Bernstein-Bezier spline (no adaptive gates; ablation A0)."""

    default_grid = {"lam_bend": [1e-6, 1e-5, 1e-4, 1e-3]}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        from ..models.dasso import DassoConfig, DassoModel
        from ..models.observation_models import GaussianObs
        from ..splines.evaluation import point_matrix

        if mesh is None:
            raise ValueError("dasso_smooth requires a triangulation mesh")
        Y2 = _ensure_2d_y(Y)
        B, inside = point_matrix(mesh, X, self.hyper.get("degree", 2), snap=True)
        cfg = DassoConfig(
            degree=self.hyper.get("degree", 2),
            lam_bend=self.hyper.get("lam_bend", 1e-5),
            mu0=self.hyper.get("mu0", 1.0),
            mu1=self.hyper.get("mu1", 1.0),
            ridge=self.hyper.get("ridge", 1e-6),
            gate_mode="none",
            max_outer=1,
        )
        self.model_ = DassoModel(mesh, cfg)
        self.fit_ = self.model_.fit(GaussianObs(B, Y2))
        self.mesh_ = mesh
        return self

    def predict(self, Xq):
        pred, _ = self.fit_.predict(Xq, snap=True)
        return pred


@register("global_c1")
class GlobalC1Baseline(DassoSmoothBaseline):
    """Near-hard global C1-constrained spline (large fixed C0 and C1 penalties)."""

    default_grid = {"lam_bend": [1e-6, 1e-5, 1e-4, 1e-3]}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        self.hyper.setdefault("mu0", 1e2)
        self.hyper.setdefault("mu1", 1e2)
        return super().fit(X, Y, mesh=mesh, seed=seed, budget=budget)


@register("tps")
class TPSBaseline(SpatialBaseline):
    """Thin-plate spline RBF (Duchon 1977; coordinate-domain, ignores tissue holes)."""

    default_grid = {"smoothing": [1e-3, 1e-2, 1e-1, 1.0, 5.0]}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        X = np.asarray(X, float)
        Y2 = _ensure_2d_y(Y)
        max_pts = int(self.hyper.get("max_points", 2500))
        if len(X) > max_pts:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X), max_pts, replace=False)
            X, Y2 = X[idx], Y2[idx]
        sm = float(self.hyper.get("smoothing", 0.1))
        self.rbf_ = RBFInterpolator(X, Y2, kernel="thin_plate_spline", smoothing=sm, degree=1)
        return self

    def predict(self, Xq):
        return np.asarray(self.rbf_(np.asarray(Xq, float)), float)


@register("local_poly")
class LocalPolyBaseline(SpatialBaseline):
    """Local linear/quadratic weighted least-squares regression with adaptive kNN Gaussian kernel."""

    default_grid = {"k": [20, 40, 80], "order": [1, 2]}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        self.X_ = np.asarray(X, float)
        self.Y_ = _ensure_2d_y(Y)
        self.tree_ = cKDTree(self.X_)
        return self

    def predict(self, Xq):
        Xq = np.asarray(Xq, float)
        k = min(int(self.hyper.get("k", 40)), len(self.X_))
        order = int(self.hyper.get("order", 1))
        dists, idxs = self.tree_.query(Xq, k=k)
        if k == 1:
            dists, idxs = dists[:, None], idxs[:, None]
        out = np.empty((len(Xq), self.Y_.shape[1]), float)
        for i in range(len(Xq)):
            dx = self.X_[idxs[i]] - Xq[i]
            h = max(float(dists[i, -1]), 1e-12)
            u = dx / h
            w = np.exp(-2.0 * (dists[i] / h) ** 2) + 1e-6
            if order == 1:
                D = np.column_stack([np.ones(k), u[:, 0], u[:, 1]])
            else:
                D = np.column_stack([np.ones(k), u[:, 0], u[:, 1], u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 1] ** 2])
            WD = D * w[:, None]
            lhs = D.T @ WD + 1e-8 * np.eye(D.shape[1])
            rhs = WD.T @ self.Y_[idxs[i]]
            beta = np.linalg.solve(lhs, rhs)
            out[i] = beta[0]
        return out


@register("linear_interp")
class LinearInterpBaseline(SpatialBaseline):
    """Delaunay piecewise-linear interpolation (nearest-neighbor outside convex hull)."""

    default_grid = {}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        X = np.asarray(X, float)
        Y2 = _ensure_2d_y(Y)
        self.lin_ = LinearNDInterpolator(X, Y2)
        self.nn_ = NearestNDInterpolator(X, Y2)
        return self

    def predict(self, Xq):
        Xq = np.asarray(Xq, float)
        pred = self.lin_(Xq)
        if pred.ndim == 1:
            pred = pred[:, None]
        bad = ~np.isfinite(pred)
        if bad.any():
            fb = self.nn_(Xq)
            if fb.ndim == 1:
                fb = fb[:, None]
            pred = np.where(bad, fb, pred)
        return pred


@register("idw")
class IDWBaseline(SpatialBaseline):
    """Inverse-distance weighting (Shepard 1968)."""

    default_grid = {"k": [8, 16, 32], "power": [1.0, 2.0]}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        self.X_ = np.asarray(X, float)
        self.Y_ = _ensure_2d_y(Y)
        self.tree_ = cKDTree(self.X_)
        return self

    def predict(self, Xq):
        Xq = np.asarray(Xq, float)
        k = min(int(self.hyper.get("k", 16)), len(self.X_))
        p = float(self.hyper.get("power", 2.0))
        d, idx = self.tree_.query(Xq, k=k)
        if k == 1:
            return self.Y_[idx]
        w = 1.0 / np.maximum(d, 1e-12) ** p
        w /= w.sum(axis=1, keepdims=True)
        return np.einsum("ij,ijg->ig", w, self.Y_[idx])


@register("knn")
class KNNBaseline(SpatialBaseline):
    """Uniform k-nearest-neighbor regression."""

    default_grid = {"k": [5, 10, 20, 40]}

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        self.X_ = np.asarray(X, float)
        self.Y_ = _ensure_2d_y(Y)
        self.tree_ = cKDTree(self.X_)
        return self

    def predict(self, Xq):
        Xq = np.asarray(Xq, float)
        k = min(int(self.hyper.get("k", 10)), len(self.X_))
        _, idx = self.tree_.query(Xq, k=k)
        if k == 1:
            return self.Y_[idx]
        return self.Y_[idx].mean(axis=1)

