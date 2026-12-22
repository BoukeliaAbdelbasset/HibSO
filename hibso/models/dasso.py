"""DASSO core: alternating minimisation of the discontinuity-aware penalised spline objective.

Objective (see docs/mathematical_formulation.md for derivation and deviations from the original spec)::

    L(C, g) =  s * sum_g rho_g(B C_g)                                  # data (Gaussian SSE or 2*NB NLL), s = |Omega|/N
             + lam * tr(C^T E C)                                       # bending energy (thin-plate-like)
             + eps * ||C - cbar||_F^2                                  # ridge towards a prior mean (null space handling)
             + sum_e [ mu0 s0_e g0_e^2 ||H0_e C||_F^2  +  G kappa0_e l_e (1-g0_e)^2
                     + mu1 s1_e g1_e^2 ||H1_e C||_F^2  +  G kappa1_e l_e (1-g1_e)^2 ]
             + eta (g0^T L g0 + g1^T L g1)

with ``s0_e = l_e / h_e^3, s1_e = l_e / h_e`` ("biharmonic" interior-penalty scaling, dimensionally consistent with
the bending energy) and hierarchy ``0 <= g1 <= g0 <= 1``.
"""
from __future__ import annotations

import resource
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import scipy.sparse as sp

from ..geometry.triangulation import Mesh
from ..splines import bernstein as bz
from ..splines.bending import bending_matrix
from ..splines.continuity import JumpOperators, build_jump_operators
from ..splines.evaluation import point_matrix
from ..optimization.coefficient_solver import SPDFactor
from ..optimization.constrained_qp import graph_laplacian
from ..optimization.gate_solver import solve_gates, gate_objective, kkt_residual
from ..optimization.convergence import Diagnostics, History, check_monotone
from .observation_models import GaussianObs, NBObs


@dataclass
class DassoConfig:
    degree: int = 2
    lam_bend: float = 1e-4
    mu0: float = 1.0
    mu1: float = 1.0
    kappa0: float = 0.3
    kappa1: float = 0.3
    eta: float = 0.0
    ridge: float = 1e-6
    scaling: str = "biharmonic"  # biharmonic | none
    gate_mode: str = "hier"  # hier | value | deriv | none
    solver: str = "direct"  # direct | cg
    max_outer: int = 40
    tol: float = 1e-8
    gate_init: float = 0.0  # non-convex problem: start from free (open) gates; see docs/mathematical_formulation.md
    nb_inner: int = 6
    update_dispersion: bool = True

    def to_dict(self):
        return asdict(self)


class Operators:
    """Mesh-dependent, data-independent operators (assembled once per mesh and degree)."""

    def __init__(self, mesh: Mesh, cfg: DassoConfig, fixed_edge_mask: np.ndarray | None = None):
        t0 = time.perf_counter()
        self.mesh, self.d = mesh, cfg.degree
        self.n_loc = bz.n_local(self.d)
        self.ndof = mesh.n_tris * self.n_loc
        self.E = bending_matrix(mesh, self.d)
        self.J: JumpOperators = build_jump_operators(mesh, self.d)
        ie = mesh.interior
        self.n_edges = len(ie)
        self.ell = mesh.lengths[ie]
        self.h = mesh.edge_height()[ie]
        if cfg.scaling == "biharmonic":
            self.s0, self.s1 = self.ell / self.h**3, self.ell / self.h
        elif cfg.scaling == "none":
            self.s0, self.s1 = self.ell.copy(), self.ell.copy()
        else:
            raise ValueError(cfg.scaling)
        adj = mesh.tri_adjacency_edges()
        w = np.sqrt(self.ell[adj[:, 0]] * self.ell[adj[:, 1]]) if len(adj) else np.zeros(0)
        self.L = graph_laplacian(self.n_edges, adj, w)
        # edges whose continuity is hard-wired (e.g. interior edges of a Powell-Sabin split)
        self.fixed = np.zeros(self.n_edges, bool) if fixed_edge_mask is None else np.asarray(fixed_edge_mask, bool)[ie]
        self.assemble_seconds = time.perf_counter() - t0

    def jump_sums(self, C):
        r0 = self.J.H0 @ C
        r1 = self.J.H1 @ C
        S0 = (r0**2).reshape(self.n_edges, self.J.nq, -1).sum((1, 2))
        S1 = (r1**2).reshape(self.n_edges, self.J.nq, -1).sum((1, 2))
        return S0, S1


@dataclass
class DassoFit:
    C: np.ndarray
    g0: np.ndarray
    g1: np.ndarray
    cfg: DassoConfig
    ops: Operators
    obs: object
    history: History
    diag: Diagnostics
    kappa0: np.ndarray
    kappa1: np.ndarray
    prior_mean: np.ndarray
    final_matrix: sp.spmatrix | None = None
    objective_parts: dict = field(default_factory=dict)

    def predict(self, X: np.ndarray, snap: bool = False):
        B, inside = point_matrix(self.ops.mesh, X, self.cfg.degree, snap=snap)
        out = B @ self.C
        if isinstance(self.obs, NBObs):
            out = np.exp(out)
        out = np.where(inside[:, None], out, np.nan)
        return out, inside

    def latent(self, X, snap=False):
        B, inside = point_matrix(self.ops.mesh, X, self.cfg.degree, snap=snap)
        return np.where(inside[:, None], B @ self.C, np.nan), inside

    @property
    def interface_prob(self):
        return 1.0 - self.g0


class DassoModel:
    def __init__(self, mesh: Mesh, cfg: DassoConfig | None = None, ops: Operators | None = None,
                 fixed_edge_mask: np.ndarray | None = None):
        self.cfg = cfg or DassoConfig()
        self.mesh = mesh
        self.ops = ops or Operators(mesh, self.cfg, fixed_edge_mask)

    # ---- assembly ---------------------------------------------------------------------------
    def penalty_matrix(self, g0, g1):
        cfg, ops = self.cfg, self.ops
        A = cfg.lam_bend * ops.E + cfg.ridge * sp.identity(ops.ndof, format="csr")
        use0 = cfg.gate_mode in ("hier", "value", "deriv", "none")
        use1 = cfg.gate_mode in ("hier", "deriv", "none")
        if use0:
            d0 = np.repeat(cfg.mu0 * ops.s0 * g0**2, ops.J.nq)
            A = A + ops.J.H0.T @ sp.diags(d0) @ ops.J.H0
        if use1:
            d1 = np.repeat(cfg.mu1 * ops.s1 * g1**2, ops.J.nq)
            A = A + ops.J.H1.T @ sp.diags(d1) @ ops.J.H1
        return A.tocsc()

    def _gate_coeffs(self, S0, S1, kappa0, kappa1, G):
        cfg, ops = self.cfg, self.ops
        q0, q1 = cfg.mu0 * ops.s0 * S0, cfg.mu1 * ops.s1 * S1
        c0, c1 = G * kappa0 * ops.ell, G * kappa1 * ops.ell
        big = 1e12
        c0 = np.where(ops.fixed, big, c0)
        c1 = np.where(ops.fixed, big, c1)
        return q0, c0, q1, c1

    def objective(self, obs, C, g0, g1, kappa0, kappa1, c_bar):
        cfg, ops = self.cfg, self.ops
        s = ops.mesh.areas.sum() / obs.N
        eta_lin = obs.B @ C
        data = s * float(np.sum(obs.value(eta_lin)))
        bend = cfg.lam_bend * float(np.sum(C * (ops.E @ C)))
        ridge = cfg.ridge * float(np.sum((C - c_bar[None, :]) ** 2))
        S0, S1 = ops.jump_sums(C)
        G = C.shape[1]
        q0, c0, q1, c1 = self._gate_coeffs(S0, S1, kappa0, kappa1, G)
        mode = cfg.gate_mode
        jump = gate = 0.0
        if mode in ("hier", "value", "deriv", "none"):
            jump += float(np.sum(q0 * g0**2))
            gate += float(np.sum(c0 * (1 - g0) ** 2)) if mode in ("hier", "value") else 0.0
        if mode in ("hier", "deriv", "none"):
            jump += float(np.sum(q1 * g1**2))
            gate += float(np.sum(c1 * (1 - g1) ** 2)) if mode in ("hier", "deriv") else 0.0
        conn = 0.0
        if cfg.eta > 0:
            conn = cfg.eta * float(g0 @ (ops.L @ g0) + (g1 @ (ops.L @ g1) if mode in ("hier", "deriv") else 0.0))
        parts = dict(data=data, bend=bend, ridge=ridge, jump=jump, gate=gate, conn=conn)
        return data + bend + ridge + jump + gate + conn, parts

    # ---- coefficient steps --------------------------------------------------------------------
    def _coef_step_gaussian(self, obs: GaussianObs, A_pen, c_bar, cache):
        ops, cfg = self.ops, self.cfg
        s = ops.mesh.areas.sum() / obs.N
        if "BtWB" not in cache:
            Bw = sp.diags(obs.w) @ obs.B
            cache["BtWB"] = (obs.B.T @ Bw).tocsc()
            cache["BtWY"] = obs.B.T @ (obs.w[:, None] * obs.Y)
        A = s * cache["BtWB"] + A_pen
        rhs = s * cache["BtWY"] + cfg.ridge * c_bar[None, :]
        fac = SPDFactor(A, cfg.solver)
        C, info = fac.solve(rhs)
        return C, A, info

    def _coef_step_nb(self, obs: NBObs, A_pen, c_bar, C):
        ops, cfg = self.ops, self.cfg
        s = ops.mesh.areas.sum() / obs.N
        G = C.shape[1]
        C = C.copy()
        info_last = None
        for g in range(G):
            cg = C[:, g].copy()

            def f_g(cv):
                eta = obs.B @ cv
                mu_val = obs.value(np.tile(eta[:, None], (1, G)))[g]
                return s * mu_val + float(cv @ (A_pen @ cv)) - 2 * cfg.ridge * float(c_bar[g] * cv.sum())

            fcur = f_g(cg)
            for _ in range(cfg.nb_inner):
                eta = obs.B @ cg
                r, W = obs.working(np.tile(eta[:, None], (1, G)))
                r, W = r[:, g], W[:, g]
                A = (s * (obs.B.T @ sp.diags(W) @ obs.B) + A_pen).tocsc()
                rhs = s * (obs.B.T @ r) - A_pen @ cg + cfg.ridge * c_bar[g] * np.ones(ops.ndof)
                fac = SPDFactor(A, cfg.solver)
                dlt, info_last = fac.solve(rhs)
                t = 1.0
                while t > 1e-6:
                    cn = cg + t * dlt
                    fn = f_g(cn)
                    if fn <= fcur + 1e-12 * abs(fcur):
                        break
                    t *= 0.5
                else:
                    break
                dec = fcur - fn
                cg, fcur = cn, fn
                if dec < 1e-10 * (1 + abs(fcur)):
                    break
            C[:, g] = cg
        return C, None, info_last

    # ---- main fit -------------------------------------------------------------------------------
    def fit(self, obs, kappa0=None, kappa1=None, C_init=None, g_init=None, prior_mean=None, verbose=False) -> DassoFit:
        cfg, ops = self.cfg, self.ops
        t_start = time.perf_counter()
        E = ops.n_edges
        G = obs.G
        k0 = np.full(E, cfg.kappa0) if kappa0 is None else np.broadcast_to(np.asarray(kappa0, float), (E,)).copy()
        k1 = np.full(E, cfg.kappa1) if kappa1 is None else np.broadcast_to(np.asarray(kappa1, float), (E,)).copy()
        c_bar = obs.prior_mean() if prior_mean is None else np.asarray(prior_mean, float)
        if g_init is None:
            g0 = np.full(E, cfg.gate_init)
            g1 = np.full(E, cfg.gate_init)
        else:
            g0, g1 = [np.asarray(a, float).copy() for a in g_init]
        if cfg.gate_mode in ("none", "deriv"):
            g0 = np.ones(E)
        if cfg.gate_mode == "none":
            g1 = np.ones(E)
        C = np.tile(c_bar[None, :], (ops.ndof, 1)) if C_init is None else C_init.copy()
        hist, diag = History(), Diagnostics()
        cache: dict = {}
        prev_obj, A_last = np.inf, None
        for it in range(cfg.max_outer):
            A_pen = self.penalty_matrix(g0, g1)
            t0 = time.perf_counter()
            try:
                if isinstance(obs, GaussianObs):
                    C, A_last, sinfo = self._coef_step_gaussian(obs, A_pen, c_bar, cache)
                else:
                    if cfg.update_dispersion and it > 0:
                        obs.update_dispersion(obs.B @ C)
                    C, A_last, sinfo = self._coef_step_nb(obs, A_pen, c_bar, C)
            except Exception as ex:  # numerical failure -> diagnostics, not silent
                diag.fail(f"coefficient step failed at outer iteration {it}: {type(ex).__name__}: {ex}")
                break
            hist.coef_seconds.append(time.perf_counter() - t0)
            if sinfo is not None:
                hist.linear_residual.append(sinfo.rel_residual)
                hist.solver_iters.append(sinfo.iterations)
                if not sinfo.converged:
                    diag.messages.append(f"linear solve residual {sinfo.rel_residual:.2e} at iter {it}")
            if not np.all(np.isfinite(C)):
                diag.fail("non-finite coefficients")
                break
            # objective after C-step (with current gates)
            obj_c, parts = self.objective(obs, C, g0, g1, k0, k1, c_bar)
            # gate step
            t0 = time.perf_counter()
            S0, S1 = ops.jump_sums(C)
            q0, c0, q1, c1 = self._gate_coeffs(S0, S1, k0, k1, G)
            ng0, ng1, ginfo = solve_gates(q0, c0, q1, c1, cfg.eta, ops.L, cfg.gate_mode)
            hist.gate_seconds.append(time.perf_counter() - t0)
            hist.gate_kkt.append(ginfo.kkt_residual)
            hist.gate_violation.append(ginfo.max_violation)
            dg = float(max(np.abs(ng0 - g0).max(initial=0), np.abs(ng1 - g1).max(initial=0)))
            g0, g1 = ng0, ng1
            obj, parts = self.objective(obs, C, g0, g1, k0, k1, c_bar)
            hist.objective.append(obj)
            hist.data.append(parts["data"])
            hist.max_dgamma.append(dg)
            if obj > obj_c + 1e-9 * (1 + abs(obj_c)):
                diag.messages.append(f"gate step increased objective at iter {it}: {obj_c:.6e} -> {obj:.6e}")
            if verbose:
                print(f"it {it:3d} obj {obj:.8e} dgamma {dg:.2e} kkt {ginfo.kkt_residual:.1e}")
            if abs(prev_obj - obj) <= cfg.tol * (1 + abs(obj)) and dg < 1e-6:
                diag.status = "converged"
                break
            prev_obj = obj
        else:
            diag.status = "max_iter"
        if diag.status == "unknown":
            diag.status = "converged"
        diag.n_outer = len(hist.objective)
        diag.monotone, diag.max_increase = check_monotone(hist.objective, 1e-8)
        if not diag.monotone:
            diag.messages.append(f"objective not monotone (max rel increase {diag.max_increase:.2e})")
        diag.wall_seconds = time.perf_counter() - t_start
        diag.peak_memory_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        return DassoFit(C, g0, g1, cfg, ops, obs, hist, diag, k0, k1, c_bar, A_last,
                        self.objective(obs, C, g0, g1, k0, k1, c_bar)[1] if diag.status != "failed" else {})
