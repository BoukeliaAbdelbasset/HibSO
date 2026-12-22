"""Edge-regularity (gate) update.

For fixed coefficients the objective restricted to the gates ``(g0, g1) in R^E x R^E`` is

    f(g) = sum_e [ q0_e g0_e^2 + c0_e (1-g0_e)^2 + q1_e g1_e^2 + c1_e (1-g1_e)^2 ]
           + eta ( g0^T L g0 + g1^T L g1 ),

    q0_e = mu0 * l_e * h_e^-3 * ||H0_e C||_F^2 ,   c0_e = G * kappa0_e * l_e   (same with index 1; see model),

subject to  0 <= g1_e <= g0_e <= 1.  It is a *strictly convex* QP (c > 0).

Derivation without coupling (eta = 0), separable in e:
  unconstrained minimiser  g0* = c0/(q0+c0),  g1* = c1/(q1+c1)  (both already in [0,1]);
  if g1* <= g0* the hierarchy is slack and this is the solution; otherwise the constraint g1 = g0 is
  active (KKT multiplier > 0) and the solution is  g = (c0+c1)/(q0+c0+q1+c1).
With coupling (eta > 0) the QP is solved with OSQP (tight tolerances + polish) and cross-checked by the
projected-gradient fixed-point residual (a KKT residual measure for convex problems with an easy projection).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .constrained_qp import graph_laplacian, project_hier, projected_gradient_qp


@dataclass
class GateInfo:
    method: str
    kkt_residual: float
    max_violation: float
    objective: float
    iterations: int


def gate_objective(g0, g1, q0, c0, q1, c1, eta=0.0, L=None):
    f = np.sum(q0 * g0**2 + c0 * (1 - g0) ** 2 + q1 * g1**2 + c1 * (1 - g1) ** 2)
    if eta > 0 and L is not None:
        f += eta * (g0 @ (L @ g0) + g1 @ (L @ g1))
    return float(f)


def _grad(g0, g1, q0, c0, q1, c1, eta, L):
    d0 = 2 * (q0 + c0) * g0 - 2 * c0
    d1 = 2 * (q1 + c1) * g1 - 2 * c1
    if eta > 0 and L is not None:
        d0 = d0 + 2 * eta * (L @ g0)
        d1 = d1 + 2 * eta * (L @ g1)
    return d0, d1


def kkt_residual(g0, g1, q0, c0, q1, c1, eta=0.0, L=None):
    """||g - Proj(g - grad f(g))||_inf; zero iff g is a KKT point (convex, so global minimiser)."""
    d0, d1 = _grad(g0, g1, q0, c0, q1, c1, eta, L)
    p0, p1 = project_hier(g0 - d0, g1 - d1)
    return float(max(np.abs(p0 - g0).max(initial=0), np.abs(p1 - g1).max(initial=0)))


def feasibility_violation(g0, g1, tol_free=True):
    v = max(
        np.maximum(-g1, 0).max(initial=0),
        np.maximum(g1 - g0, 0).max(initial=0),
        np.maximum(g0 - 1, 0).max(initial=0),
    )
    return float(v)


def solve_gates(q0, c0, q1, c1, eta=0.0, L=None, mode="hier", init=None, solver="auto"):
    """Return ``(g0, g1, GateInfo)``.

    mode: ``hier`` (both gates, hierarchy), ``value`` (g0 adaptive, derivative term absent: g1 := g0 reported),
    ``deriv`` (g0 == 1 fixed, g1 adaptive in [0,1]), ``none`` (both == 1).
    """
    E = len(q0)
    if mode == "none":
        one = np.ones(E)
        return one, one.copy(), GateInfo("fixed", 0.0, 0.0, gate_objective(one, one, q0, c0, q1, c1), 0)
    if mode == "value":
        q1z = np.zeros(E)
        c1z = np.zeros(E)
        g0, _, info = solve_gates(q0, c0, q1z, c1z, eta, L, "_single0", init, solver)
        return g0, g0.copy(), info
    if mode == "_single0":
        # min q0 g^2 + c0 (1-g)^2 + eta g^T L g  on [0,1]; (u unused)
        if eta == 0 or L is None or E == 0:
            g = c0 / (q0 + c0)
            f = gate_objective(g, np.zeros(E), q0, c0, 0 * q0, 0 * c0)
            return g, g.copy(), GateInfo("closed-form", 0.0, 0.0, f, 0)
        return _osqp_hier(q0, c0, np.zeros(E), np.ones(E), eta, L, force_deriv_off=True)
    if mode == "deriv":
        one = np.ones(E)
        if eta == 0 or L is None or E == 0:
            g1 = c1 / (q1 + c1)
            f = gate_objective(one, g1, 0 * q0, 0 * c0, q1, c1)
            return one, g1, GateInfo("closed-form", 0.0, 0.0, f, 0)
        return _osqp_hier(q0, c0, q1, c1, eta, L, fix_v1=True)
    assert mode == "hier"
    if eta == 0 or L is None or E == 0:
        a0, a1 = c0 / (q0 + c0), c1 / (q1 + c1)
        viol = a1 > a0
        g = (c0 + c1) / (q0 + c0 + q1 + c1)
        g0 = np.where(viol, g, a0)
        g1 = np.where(viol, g, a1)
        k = kkt_residual(g0, g1, q0, c0, q1, c1)
        return g0, g1, GateInfo("closed-form", k, feasibility_violation(g0, g1), gate_objective(g0, g1, q0, c0, q1, c1), 0)
    return _osqp_hier(q0, c0, q1, c1, eta, L)


def _osqp_hier(q0, c0, q1, c1, eta, L, fix_v1=False, force_deriv_off=False):
    import osqp

    E = len(q0)
    I = sp.identity(E, format="csc")
    P = sp.block_diag([sp.diags(2 * (q0 + c0)) + 2 * eta * L, sp.diags(2 * (q1 + c1)) + 2 * eta * L], format="csc")
    if force_deriv_off:
        P = sp.block_diag([sp.diags(2 * (q0 + c0)) + 2 * eta * L, sp.identity(E) * 2.0], format="csc")
        qv = np.r_[-2 * c0, np.zeros(E)]
    else:
        qv = np.r_[-2 * c0, -2 * c1]
    A = sp.vstack([sp.hstack([I, 0 * I]), sp.hstack([0 * I, I]), sp.hstack([-I, I])], format="csc")
    lo = np.r_[np.zeros(E), np.zeros(E), -np.inf * np.ones(E)]
    up = np.r_[np.ones(E), np.ones(E), np.zeros(E)]
    if fix_v1:
        lo[:E] = 1.0
    if force_deriv_off:
        up[E:2 * E] = 0.0
        up[2 * E:] = np.inf
        lo[2 * E:] = -np.inf
        # u fixed to 0 -> constraint u<=v inactive
        A = sp.vstack([sp.hstack([I, 0 * I]), sp.hstack([0 * I, I]), sp.hstack([0 * I, 0 * I])], format="csc")
    prob = osqp.OSQP()
    prob.setup(sp.csc_matrix(P), qv, A, lo, up, eps_abs=1e-10, eps_rel=1e-10, max_iter=200000, polishing=True, verbose=False)
    res = prob.solve()
    x = res.x
    g0, g1 = np.clip(x[:E], 0, 1), np.clip(x[E:], 0, 1)
    if force_deriv_off:
        k = _kkt_single(g0, q0, c0, eta, L)
        f = float(np.sum(q0 * g0**2 + c0 * (1 - g0) ** 2) + eta * g0 @ (L @ g0))
        return g0, g0.copy(), GateInfo("osqp", k, feasibility_violation(g0, 0 * g0), f, int(res.info.iter))
    g1 = np.minimum(g1, g0)
    k = kkt_residual(g0, g1, q0, c0, q1, c1, eta, L) if not fix_v1 else _kkt_fixed(g1, q1, c1, eta, L)
    f = gate_objective(g0, g1, q0, c0, q1, c1, eta, L)
    return g0, g1, GateInfo("osqp", k, feasibility_violation(g0, g1), f, int(res.info.iter))


def _kkt_single(g, q, c, eta, L):
    d = 2 * (q + c) * g - 2 * c + 2 * eta * (L @ g)
    return float(np.abs(np.clip(g - d, 0, 1) - g).max(initial=0))


def _kkt_fixed(g1, q1, c1, eta, L):
    return _kkt_single(g1, q1, c1, eta, L)
