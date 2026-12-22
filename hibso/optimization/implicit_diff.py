"""Differentiable DASSO: explicit sparse solve with implicit (adjoint) differentiation.

Coefficient update (Gaussian likelihood, fixed gates g):  A(g) C = R,  R independent of g, with

    A(g) = A_0 + H0^T diag(mu0 s0 g0^2) H0 + H1^T diag(mu1 s1 g1^2) H1 .

For a scalar loss L(C), the implicit function theorem gives (A symmetric)

    Lambda = A^{-1} dL/dC ,      dL/dg0_e = - 2 g0_e mu0 s0_e  sum_{rows of e, channels} (H0 Lambda)(H0 C),

and analogously for g1, i.e. one extra sparse solve against the *already factorised* A per backward pass.
The gate map g(C, kappa) is the closed-form hierarchical update of ``gate_solver`` (``eta = 0``) written in torch,
so that gradients flow  kappa -> g -> C -> loss  through K unrolled alternating rounds. (With the connectivity
regulariser, eta > 0, the gate map is a QP solution; differentiating it needs the KKT system and is NOT implemented -
the learned operator therefore uses eta = 0, which is documented as a limitation.)
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from .coefficient_solver import SPDFactor


class _Ctx:
    """Non-tensor payload for the autograd function."""

    def __init__(self, model, A0: sp.spmatrix, rhs: np.ndarray):
        self.model, self.A0, self.rhs = model, A0, rhs


class SPDGateSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g0: torch.Tensor, g1: torch.Tensor, payload: _Ctx):
        model = payload.model
        cfg, ops = model.cfg, model.ops
        g0n, g1n = g0.detach().cpu().numpy(), g1.detach().cpu().numpy()
        A = payload.A0 + _jump_part(ops, cfg, g0n, g1n)
        fac = SPDFactor(A.tocsc(), cfg.solver)
        C, info = fac.solve(payload.rhs)
        ctx.fac, ctx.C, ctx.payload, ctx.g0n, ctx.g1n = fac, C, payload, g0n, g1n
        return torch.from_numpy(C).to(g0.dtype)

    @staticmethod
    def backward(ctx, gC):
        model = ctx.payload.model
        cfg, ops = model.cfg, model.ops
        Lam, _ = ctx.fac.solve(gC.detach().cpu().numpy())
        C = ctx.C
        E, nq = ops.n_edges, ops.J.nq
        r0 = (ops.J.H0 @ Lam) * (ops.J.H0 @ C)
        r1 = (ops.J.H1 @ Lam) * (ops.J.H1 @ C)
        s0 = r0.reshape(E, nq, -1).sum((1, 2))
        s1 = r1.reshape(E, nq, -1).sum((1, 2))
        d0 = -2 * ctx.g0n * cfg.mu0 * ops.s0 * s0
        d1 = -2 * ctx.g1n * cfg.mu1 * ops.s1 * s1
        if cfg.gate_mode == "value":
            d1 = np.zeros_like(d1)
        return torch.from_numpy(d0).to(gC.dtype), torch.from_numpy(d1).to(gC.dtype), None


def _jump_part(ops, cfg, g0, g1):
    d0 = np.repeat(cfg.mu0 * ops.s0 * g0**2, ops.J.nq)
    A = ops.J.H0.T @ sp.diags(d0) @ ops.J.H0
    if cfg.gate_mode != "value":
        d1 = np.repeat(cfg.mu1 * ops.s1 * g1**2, ops.J.nq)
        A = A + ops.J.H1.T @ sp.diags(d1) @ ops.J.H1
    return A


def _to_torch_csr(M: sp.spmatrix):
    M = M.tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(M.indptr).long(), torch.from_numpy(M.indices).long(),
                                   torch.from_numpy(M.data), size=M.shape, dtype=torch.float64)


class DifferentiableDasso:
    """K-round unrolled alternating scheme (Gaussian likelihood) differentiable w.r.t. kappa0, kappa1."""

    def __init__(self, model, obs, rounds: int = 3, prior_mean=None):
        from ..models.observation_models import GaussianObs

        assert isinstance(obs, GaussianObs), "differentiable path implemented for the Gaussian likelihood"
        assert model.cfg.gate_mode in ("hier", "value"), "differentiable path supports hierarchical/value gates"
        self.model, self.obs, self.rounds = model, obs, rounds
        cfg, ops = model.cfg, model.ops
        s = ops.mesh.areas.sum() / obs.N
        self.c_bar = obs.prior_mean() if prior_mean is None else np.asarray(prior_mean)
        BtWB = (obs.B.T @ sp.diags(obs.w) @ obs.B).tocsc()
        self.A0 = (s * BtWB + cfg.lam_bend * ops.E + cfg.ridge * sp.identity(ops.ndof)).tocsc()
        self.rhs = s * (obs.B.T @ (obs.w[:, None] * obs.Y)) + cfg.ridge * self.c_bar[None, :]
        self.payload = _Ctx(model, self.A0, self.rhs)
        self.H0t, self.H1t = _to_torch_csr(ops.J.H0), _to_torch_csr(ops.J.H1)
        self.t = {k: torch.from_numpy(np.asarray(v)).double() for k, v in
                  dict(s0=ops.s0, s1=ops.s1, ell=ops.ell).items()}
        self.fixed = torch.from_numpy(ops.fixed)

    def gates(self, C: torch.Tensor, k0: torch.Tensor, k1: torch.Tensor):
        cfg, ops = self.model.cfg, self.model.ops
        E, nq, G = ops.n_edges, ops.J.nq, C.shape[1]
        r0 = torch.sparse.mm(self.H0t, C)
        r1 = torch.sparse.mm(self.H1t, C)
        S0 = (r0**2).reshape(E, nq, G).sum((1, 2))
        S1 = (r1**2).reshape(E, nq, G).sum((1, 2))
        q0 = cfg.mu0 * self.t["s0"] * S0
        q1 = cfg.mu1 * self.t["s1"] * S1
        big = torch.tensor(1e12, dtype=torch.float64)
        c0 = torch.where(self.fixed, big, G * k0 * self.t["ell"])
        c1 = torch.where(self.fixed, big, G * k1 * self.t["ell"])
        if cfg.gate_mode == "value":
            g0 = c0 / (q0 + c0)
            return g0, g0.clone()
        a0, a1 = c0 / (q0 + c0), c1 / (q1 + c1)
        g = (c0 + c1) / (q0 + c0 + q1 + c1)
        viol = a1 > a0
        return torch.where(viol, g, a0), torch.where(viol, g, a1)

    def forward(self, k0: torch.Tensor, k1: torch.Tensor):
        E = self.model.ops.n_edges
        z = torch.zeros(E, dtype=torch.float64)
        C = SPDGateSolve.apply(z, z.clone(), self.payload)  # free fit (g = 0): independent of kappa
        for _ in range(self.rounds):
            g0, g1 = self.gates(C, k0, k1)
            C = SPDGateSolve.apply(g0, g1, self.payload)
        return C, g0, g1
