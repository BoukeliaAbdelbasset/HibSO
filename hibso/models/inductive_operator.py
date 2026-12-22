"""Inductive cross-slide DASSO: one set of edge-network parameters theta shared by all slides.

Training objective (bilevel, slide-wise): for each training slide s and a spatial block split
(train blocks / held-out blocks),

    min_theta  sum_s  || Y_ho - B_ho C_s(theta) ||^2 ,

with C_s(theta) the K-round unrolled DASSO solve using kappa_e = kappa_base exp(g_theta(z_e)). The model is
selected on held-out blocks of *validation patients* and finally applied, with theta frozen, to unseen patients.
No gate/kappa value is fitted on a test slide's held-out data.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from ..optimization.implicit_diff import DifferentiableDasso
from .dasso import DassoModel
from .edge_network import EdgeNetwork
from .observation_models import GaussianObs


@dataclass
class SlideProblem:
    slide_id: str
    patient_id: str
    model: DassoModel
    obs: GaussianObs  # training observations (visible)
    B_ho: object  # sparse (n_ho, ndof) evaluation for held-out targets
    Y_ho: np.ndarray  # (n_ho, G)
    feats: np.ndarray  # (E, F)
    _dd: DifferentiableDasso | None = None

    @property
    def dd(self):
        if self._dd is None:
            self._dd = DifferentiableDasso(self.model, self.obs, rounds=self.model.cfg_rounds if hasattr(self.model, "cfg_rounds") else 3)
        return self._dd


class InductiveDasso:
    def __init__(self, n_features: int, kappa0: float, kappa1: float, rounds: int = 3, hidden: int = 32, seed: int = 0,
                 learn: bool = True):
        torch.manual_seed(seed)
        self.net = EdgeNetwork(n_features, hidden)
        self.kappa0, self.kappa1, self.rounds, self.learn = kappa0, kappa1, rounds, learn
        self.history = {"train": [], "val": [], "epoch_seconds": []}
        self.best_state = None

    def kappas(self, feats: np.ndarray):
        z = torch.from_numpy(feats)
        if not self.learn:
            E = len(feats)
            return (torch.full((E,), self.kappa0, dtype=torch.float64), torch.full((E,), self.kappa1, dtype=torch.float64))
        l0, l1 = self.net(z)
        return self.kappa0 * torch.exp(l0), self.kappa1 * torch.exp(l1)

    def _dd(self, p: SlideProblem):
        if p._dd is None:
            p._dd = DifferentiableDasso(p.model, p.obs, rounds=self.rounds)
        return p._dd

    def slide_loss(self, p: SlideProblem):
        k0, k1 = self.kappas(p.feats)
        C, g0, g1 = self._dd(p).forward(k0, k1)
        pred = torch.sparse.mm(_csr(p.B_ho), C)
        return torch.mean((pred - torch.from_numpy(p.Y_ho)) ** 2), C, g0, g1

    def fit(self, train: list[SlideProblem], val: list[SlideProblem], epochs: int = 60, lr: float = 3e-3,
            weight_decay: float = 1e-4, patience: int = 15, verbose: bool = False):
        F = np.vstack([p.feats for p in train])
        self.net.set_normalisation(F)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        best, bad = np.inf, 0
        for ep in range(epochs):
            t0 = time.perf_counter()
            tot = 0.0
            order = np.random.default_rng(ep).permutation(len(train))
            for i in order:
                opt.zero_grad()
                loss, *_ = self.slide_loss(train[i])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                tot += loss.item()
            with torch.no_grad():
                v = float(np.mean([self.slide_loss(p)[0].item() for p in val])) if val else tot / len(train)
            self.history["train"].append(tot / len(train))
            self.history["val"].append(v)
            self.history["epoch_seconds"].append(time.perf_counter() - t0)
            if verbose:
                print(f"epoch {ep:3d} train {tot/len(train):.5f} val {v:.5f}")
            if v < best - 1e-6:
                best, bad = v, 0
                self.best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= patience:
                    break
        if self.best_state is not None:
            self.net.load_state_dict(self.best_state)
        return self

    @torch.no_grad()
    def predict_slide(self, p: SlideProblem):
        loss, C, g0, g1 = self.slide_loss(p)
        return C.numpy(), g0.numpy(), g1.numpy(), loss.item()


def _csr(M):
    M = M.tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(M.indptr).long(), torch.from_numpy(M.indices).long(),
                                   torch.from_numpy(M.data), size=M.shape, dtype=torch.float64)
