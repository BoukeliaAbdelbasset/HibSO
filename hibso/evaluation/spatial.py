"""Spatially blocked splits and hyperparameter selection (training data only)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


def block_labels(X: np.ndarray, n_blocks: int, seed: int = 0) -> np.ndarray:
    """Assign points to spatial blocks = Voronoi cells of k-means-like centres (deterministic given seed)."""
    rng = np.random.default_rng(seed)
    centres = X[rng.choice(len(X), n_blocks, replace=False)]
    for _ in range(15):
        lab = cKDTree(centres).query(X)[1]
        for k in range(n_blocks):
            if (lab == k).any():
                centres[k] = X[lab == k].mean(0)
    return cKDTree(centres).query(X)[1]


def blocked_holdout(X: np.ndarray, holdout_frac: float = 0.2, n_blocks: int = 20, seed: int = 0, buffer: float = 0.0):
    """Hold out whole spatial blocks. Returns (train_idx, test_idx, buffer_idx).

    ``buffer`` (in coordinate units) removes *training* points closer than ``buffer`` to any held-out point,
    so that neighbourhood construction cannot leak held-out information (ring of excluded points returned as
    ``buffer_idx``; they are neither used for training nor testing).
    """
    lab = block_labels(X, n_blocks, seed)
    rng = np.random.default_rng(seed + 1)
    nb = max(int(round(holdout_frac * n_blocks)), 1)
    ho_blocks = rng.choice(n_blocks, nb, replace=False)
    test = np.isin(lab, ho_blocks)
    train = ~test
    buf = np.zeros(len(X), bool)
    if buffer > 0 and test.any():
        d = cKDTree(X[test]).query(X[train])[0]
        idx_train = np.where(train)[0]
        buf[idx_train[d < buffer]] = True
        train = train & ~buf
    return np.where(train)[0], np.where(test)[0], np.where(buf)[0]


def kfold_blocked(X: np.ndarray, k: int = 5, n_blocks: int = 30, seed: int = 0, buffer: float = 0.0):
    """K spatial-block folds (each block in exactly one fold)."""
    lab = block_labels(X, n_blocks, seed)
    rng = np.random.default_rng(seed + 7)
    perm = rng.permutation(n_blocks)
    fold_of_block = np.empty(n_blocks, int)
    fold_of_block[perm] = np.arange(n_blocks) % k
    fold = fold_of_block[lab]
    out = []
    for f in range(k):
        test = fold == f
        train = ~test
        if buffer > 0:
            d = cKDTree(X[test]).query(X[train])[0]
            idx = np.where(train)[0]
            train[idx[d < buffer]] = False
        out.append((np.where(train)[0], np.where(test)[0]))
    return out


@dataclass
class CVResult:
    best: dict
    table: list


def grid_select(score_fn, grid: dict) -> CVResult:
    """Exhaustive grid search; ``score_fn(params) -> float`` (lower is better)."""
    keys = list(grid)
    rows, best, best_s = [], None, np.inf
    for vals in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, vals))
        try:
            s = float(score_fn(p))
        except Exception as ex:  # record failures, never hide
            s = np.inf
            p = {**p, "error": f"{type(ex).__name__}: {ex}"}
        rows.append({**p, "cv_score": s})
        if s < best_s:
            best, best_s = {k: p[k] for k in keys}, s
    return CVResult(best if best is not None else {}, rows)
