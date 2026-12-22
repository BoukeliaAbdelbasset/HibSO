"""Geometry-aware edge network  kappa_e = kappa_base * exp(g_theta(z_e)).

All inputs ``z_e`` are *scalars invariant under rigid motions* (and under uniform rescaling when expressed
relative to the slide's median edge length): edge length, adjacent-triangle areas / angles, boundary proximity,
and local data statistics computed from the *training observations only* (local one-sided means -> contrast and
signal-to-noise ratio). The last layer is zero-initialised so that theta = 0 reproduces the non-learned model
(ablation A11).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from ..geometry.quality import triangle_angles

FEATURE_NAMES = ["log_len", "log_height", "log_area_ratio", "min_angle", "log_bdry_dist",
                 "log_n_plus", "log_n_minus", "contrast_z", "log_contrast_ratio", "log_local_noise"]


def edge_features(mesh, ops, X: np.ndarray, Y: np.ndarray, aux: np.ndarray | None = None, radius_mult: float = 3.0):
    """Invariant edge features, shape (E_int, F). ``Y`` (N, G) are standardised channels used for local contrast.

    ``aux`` optional (N, A) auxiliary measurements at the *same* locations (e.g. marker genes not part of the
    target channels, or histology embeddings); their local contrasts are appended.
    """
    ie = mesh.interior
    mid = mesh.midpoints[ie]
    nrm = mesh.normals[ie]
    ell, h = ops.ell, ops.h
    lmed, hmed = np.median(ell), np.median(h)
    A = mesh.areas
    Ap, Am = A[mesh.edge_tris[ie, 0]], A[mesh.edge_tris[ie, 1]]
    ang = triangle_angles(mesh).min(1)
    amin = np.minimum(ang[mesh.edge_tris[ie, 0]], ang[mesh.edge_tris[ie, 1]]) / 60.0
    bd = _boundary_dist(mesh, mid)
    f = [np.log(ell / lmed), np.log(h / hmed), np.abs(np.log(Ap / Am)), amin, np.log1p(bd / h)]
    tree = cKDTree(X)
    rad = radius_mult * h
    cols = []
    chans = [Y] + ([aux] if aux is not None else [])
    nplus = np.zeros(len(ie))
    nminus = np.zeros(len(ie))
    contrast = [np.zeros(len(ie)) for _ in chans]
    noise = [np.zeros(len(ie)) for _ in chans]
    nb = tree.query_ball_point(mid, rad)
    for e, idx in enumerate(nb):
        if len(idx) < 2:
            continue
        idx = np.asarray(idx)
        d = X[idx] - mid[e]
        side = d @ nrm[e]
        w = np.exp(-0.5 * (np.sum(d**2, 1) / (0.5 * rad[e]) ** 2))
        pm, mm = side > 0, side <= 0
        nplus[e], nminus[e] = pm.sum(), mm.sum()
        if pm.sum() < 2 or mm.sum() < 2:
            continue
        for k, Z in enumerate(chans):
            Zi = Z[idx]
            up = np.average(Zi[pm], axis=0, weights=w[pm])
            um = np.average(Zi[mm], axis=0, weights=w[mm])
            res = np.concatenate([Zi[pm] - up, Zi[mm] - um])
            sd = np.sqrt(np.mean(res**2, 0) + 1e-6)
            se = sd * np.sqrt(1.0 / max(pm.sum(), 1) + 1.0 / max(mm.sum(), 1))
            z = np.abs(up - um) / se
            contrast[k][e] = np.mean(z)
            noise[k][e] = np.mean(sd)
    f += [np.log1p(nplus), np.log1p(nminus)]
    for k in range(len(chans)):
        f += [np.log1p(contrast[k]), np.log1p(contrast[k] / (1 + noise[k])), np.log(noise[k] + 1e-3)]
    return np.stack(f, 1).astype(np.float64)


def _boundary_dist(mesh, pts):
    be = mesh.boundary
    mids = mesh.midpoints[be]
    return cKDTree(mids).query(pts)[0]


class EdgeNetwork(nn.Module):
    def __init__(self, n_in: int, hidden: int = 32, max_log: float = 4.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.max_log = max_log
        self.register_buffer("mu", torch.zeros(n_in))
        self.register_buffer("sd", torch.ones(n_in))

    def set_normalisation(self, F: np.ndarray):
        self.mu.copy_(torch.from_numpy(F.mean(0)).float())
        self.sd.copy_(torch.from_numpy(F.std(0) + 1e-6).float())

    def forward(self, z: torch.Tensor):
        out = self.net((z.float() - self.mu) / self.sd).double()
        out = self.max_log * torch.tanh(out / self.max_log)
        return out[:, 0], out[:, 1]  # log-modulations of kappa0, kappa1
