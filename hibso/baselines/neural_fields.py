"""Coordinate-based implicit neural representation baselines (PyTorch).

Methods
-------
* ``mlp``: Standard ReLU coordinate MLP.
* ``fourier_mlp``: Random Fourier-feature MLP (Tancik et al. 2020, NeurIPS, doi:10.48550/arXiv.2006.10739).
* ``siren``: Sinusoidal Representation Network (Sitzmann et al. 2020, NeurIPS, doi:10.48550/arXiv.2006.09661).

All three are coordinate-domain models (they ignore tissue cavities unless masked externally) and are trained
per slide with early stopping on an internal spatial-block validation split of the *training* data.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from . import SpatialBaseline, register


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _SineLayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, omega0: float = 30.0, is_first: bool = False):
        super().__init__()
        self.omega0 = omega0
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1.0 / in_f, 1.0 / in_f)
            else:
                b = np.sqrt(6.0 / in_f) / omega0
                self.linear.weight.uniform_(-b, b)

    def forward(self, x):
        return torch.sin(self.omega0 * self.linear(x))


class _CoordBase(SpatialBaseline):
    def _build_net(self, g_out: int, seed: int) -> nn.Module:
        raise NotImplementedError

    def fit(self, X, Y, mesh=None, seed=0, budget=None):
        torch.manual_seed(seed)
        np.random.seed(seed)
        X = np.asarray(X, float)
        Y2 = np.asarray(Y, float)
        if Y2.ndim == 1:
            Y2 = Y2[:, None]
        self.x_mu_ = X.mean(0)
        self.x_sd_ = X.std(0) + 1e-6
        self.y_mu_ = Y2.mean(0)
        self.y_sd_ = Y2.std(0) + 1e-6
        Xn = (X - self.x_mu_) / self.x_sd_
        Yn = (Y2 - self.y_mu_) / self.y_sd_

        # Internal split from training points only (15% validation)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(Xn))
        n_val = max(int(0.15 * len(Xn)), 1)
        val_i, tr_i = perm[:n_val], perm[n_val:]
        dev = _device()
        self.dev_ = dev
        Xt = torch.tensor(Xn[tr_i], dtype=torch.float32, device=dev)
        Yt = torch.tensor(Yn[tr_i], dtype=torch.float32, device=dev)
        Xv = torch.tensor(Xn[val_i], dtype=torch.float32, device=dev)
        Yv = torch.tensor(Yn[val_i], dtype=torch.float32, device=dev)

        epochs = int((budget or {}).get("epochs", self.hyper.get("epochs", 400)))
        lr = float(self.hyper.get("lr", 1e-3))
        self.net_ = self._build_net(Y2.shape[1], seed).to(dev)
        opt = torch.optim.Adam(self.net_.parameters(), lr=lr, weight_decay=float(self.hyper.get("wd", 1e-5)))
        best, best_state, bad = float("inf"), None, 0
        for ep in range(epochs):
            self.net_.train()
            opt.zero_grad()
            loss = torch.mean((self.net_(Xt) - Yt) ** 2)
            loss.backward()
            opt.step()
            if (ep + 1) % 10 == 0 or ep == epochs - 1:
                self.net_.eval()
                with torch.no_grad():
                    vl = float(torch.mean((self.net_(Xv) - Yv) ** 2).item())
                if vl < best - 1e-6:
                    best, best_state, bad = vl, copy.deepcopy(self.net_.state_dict()), 0
                else:
                    bad += 1
                    if bad >= 10:
                        break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.net_.eval()
        return self

    def predict(self, Xq):
        Xq = np.asarray(Xq, float)
        Xn = (Xq - self.x_mu_) / self.x_sd_
        with torch.no_grad():
            t = torch.tensor(Xn, dtype=torch.float32, device=self.dev_)
            out = self.net_(t).cpu().numpy()
        return out * self.y_sd_ + self.y_mu_


@register("mlp")
class MLPBaseline(_CoordBase):
    """Standard ReLU coordinate MLP."""

    default_grid = {"hidden": [64, 128], "lr": [1e-3, 3e-3]}

    def _build_net(self, g_out: int, seed: int) -> nn.Module:
        h = int(self.hyper.get("hidden", 64))
        return nn.Sequential(
            nn.Linear(2, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, g_out)
        )


class _FourierMLP(nn.Module):
    def __init__(self, g_out: int, hidden: int = 64, n_freq: int = 64, sigma: float = 3.0, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        B = torch.randn(2, n_freq, generator=gen) * sigma
        self.register_buffer("B", B)
        self.net = nn.Sequential(
            nn.Linear(2 * n_freq, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, g_out)
        )

    def forward(self, x):
        proj = 2.0 * np.pi * (x @ self.B)
        return self.net(torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1))


@register("fourier_mlp")
class FourierMLPBaseline(_CoordBase):
    """Random Fourier-feature MLP (Tancik et al. 2020, doi:10.48550/arXiv.2006.10739)."""

    default_grid = {"sigma": [0.5, 1.5, 3.0]}

    def _build_net(self, g_out: int, seed: int) -> nn.Module:
        return _FourierMLP(
            g_out,
            hidden=int(self.hyper.get("hidden", 64)),
            n_freq=int(self.hyper.get("n_freq", 64)),
            sigma=float(self.hyper.get("sigma", 1.5)),
            seed=seed,
        )


@register("siren")
class SIRENBaseline(_CoordBase):
    """SIREN periodic-activation coordinate network (Sitzmann et al. 2020, doi:10.48550/arXiv.2006.09661)."""

    default_grid = {"omega0": [5.0, 15.0, 30.0]}

    def _build_net(self, g_out: int, seed: int) -> nn.Module:
        h = int(self.hyper.get("hidden", 64))
        w0 = float(self.hyper.get("omega0", 15.0))
        last = nn.Linear(h, g_out)
        with torch.no_grad():
            b = np.sqrt(6.0 / h) / w0
            last.weight.uniform_(-b, b)
        return nn.Sequential(
            _SineLayer(2, h, omega0=w0, is_first=True),
            _SineLayer(h, h, omega0=w0),
            _SineLayer(h, h, omega0=w0),
            last,
        )

