"""Transductive graph autoencoder baselines (PyTorch Geometric).

IMPORTANT PROVENANCE NOTE
-------------------------
Official ``STAGATE``, ``GraphST``, and ``SpaGCN`` packages are not pip-installable in this environment
(documented in ``docs/research/baseline_notes.md``). The classes below are *clearly labelled style
re-implementations* built with ``torch_geometric`` solely for spatial *field reconstruction* (not clustering):

* ``gat_ae_stagate_style``: 2-layer graph-attention autoencoder inspired by STAGATE
  (Dong & Zhang 2022, Nature Communications, doi:10.1038/s41467-022-29439-6); cell-type-aware pruning omitted.
* ``gcn_ae``: 2-layer GCN autoencoder in the spirit of GraphST/SpaGCN backbones
  (Long et al. 2023, doi:10.1038/s41467-023-36796-3; Hu et al. 2021, doi:10.1038/s41592-021-01255-8).

Both are transductive: ``predict(Xq)`` builds a kNN graph over observed nodes + query nodes (coordinates only;
held-out query values are masked to zero with a binary mask indicator). No labels or held-out values leak.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from torch_geometric.nn import GATConv, GCNConv

from . import SpatialBaseline, register


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_knn_edge_index(X: np.ndarray, k: int) -> torch.Tensor:
    k = min(k, len(X) - 1)
    tree = cKDTree(X)
    _, idx = tree.query(X, k=k + 1)
    src = np.repeat(np.arange(len(X)), k)
    dst = idx[:, 1:].ravel()
    # symmetric undirected edges
    s = np.concatenate([src, dst])
    d = np.concatenate([dst, src])
    return torch.tensor(np.stack([s, d], axis=0), dtype=torch.long)


class _GraphAEBase(SpatialBaseline):
    conv_cls = GCNConv

    def _make_model(self, in_dim: int, hidden: int, out_dim: int) -> nn.Module:
        cls = self.conv_cls
        if cls is GATConv:
            class _Net(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.c1 = GATConv(in_dim, hidden, heads=2, concat=False)
                    self.c2 = GATConv(hidden, out_dim, heads=1, concat=False)
                    self.act = nn.ELU()

                def forward(self, x, ei):
                    return self.c2(self.act(self.c1(x, ei)), ei)
            return _Net()

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.c1 = GCNConv(in_dim, hidden)
                self.c2 = GCNConv(hidden, out_dim)
                self.act = nn.ELU()

            def forward(self, x, ei):
                return self.c2(self.act(self.c1(x, ei)), ei)
        return _Net()

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        # Defer full transductive training to predict(Xq) when query coordinates are known,
        # OR fit an inductive snapshot on observed data so hyperparam selection stays fast.
        self.X_ = np.asarray(X, float)
        Y2 = np.asarray(Y, float)
        self.Y_ = Y2[:, None] if Y2.ndim == 1 else Y2
        self.seed_ = seed
        self.budget_ = budget or {}
        self.y_mu_ = self.Y_.mean(0)
        self.y_sd_ = self.Y_.std(0) + 1e-6
        self.x_mu_ = self.X_.mean(0)
        self.x_sd_ = self.X_.std(0) + 1e-6
        return self

    def predict(self, Xq):
        torch.manual_seed(self.seed_)
        rng = np.random.default_rng(self.seed_)
        Xq = np.asarray(Xq, float)
        n_obs = len(self.X_)
        n_q = len(Xq)
        k = int(self.hyper.get("k", 12))
        hidden = int(self.hyper.get("hidden", 32))
        epochs = int(self.budget_.get("epochs", self.hyper.get("epochs", 180)))
        lr = float(self.hyper.get("lr", 5e-3))

        X_all = np.vstack([self.X_, Xq])
        ei = _build_knn_edge_index(X_all, k)
        Yn = (self.Y_ - self.y_mu_) / self.y_sd_
        G = Yn.shape[1]
        Xn_all = (X_all - self.x_mu_) / self.x_sd_

        dev = _device()
        ei = ei.to(dev)
        Y_obs_t = torch.tensor(Yn, dtype=torch.float32, device=dev)
        coords_t = torch.tensor(Xn_all, dtype=torch.float32, device=dev)

        # Input features: [y_masked (G), is_observed (1), x_norm (2)]
        model = self._make_model(G + 3, hidden, G).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        for _ in range(epochs):
            model.train()
            mask = rng.random(n_obs) < 0.25
            if not mask.any():
                mask[rng.integers(n_obs)] = True
            feat = torch.zeros((n_obs + n_q, G + 3), dtype=torch.float32, device=dev)
            vis = torch.tensor(~mask, dtype=torch.bool, device=dev)
            feat[:n_obs][vis, :G] = Y_obs_t[vis]
            feat[:n_obs][vis, G] = 1.0
            feat[:, G + 1 :] = coords_t
            pred = model(feat, ei)
            loss = torch.mean((pred[:n_obs][~vis] - Y_obs_t[~vis]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            feat = torch.zeros((n_obs + n_q, G + 3), dtype=torch.float32, device=dev)
            feat[:n_obs, :G] = Y_obs_t
            feat[:n_obs, G] = 1.0
            feat[:, G + 1 :] = coords_t
            out = model(feat, ei)[n_obs:].cpu().numpy()
        return out * self.y_sd_ + self.y_mu_


@register("gat_ae_stagate_style")
class GATStagateStyleBaseline(_GraphAEBase):
    """STAGATE-style 2-layer GAT autoencoder (NOT official package; doi:10.1038/s41467-022-29439-6)."""

    conv_cls = GATConv
    default_grid = {"k": [8, 16], "hidden": [32]}


@register("gcn_ae")
class GCNAEBaseline(_GraphAEBase):
    """GraphST/SpaGCN-style 2-layer GCN autoencoder (NOT official packages)."""

    conv_cls = GCNConv
    default_grid = {"k": [8, 16], "hidden": [32]}

