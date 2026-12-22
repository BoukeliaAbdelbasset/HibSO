"""Interface-aware mesh-independent HiBSO v3 candidates.

Compares two principled approaches against frozen `HiBSO-L1` (src/dasso/models/hibso_l1.py):

Approach A — `HiBSOAdaptModel` (Adaptive Interface-Conforming Remeshing):
    1. Fit a pilot strictly convex Charbonnier `HiBSO-L1` on the initial conforming mesh T_0.
    2. Compute a per-triangle discontinuity indicator combining incident value-jump norms J_e^(0)
       and local gradient magnitude ||grad f_T||_2.
    3. Refine high-indicator triangles locally via Shewchuk Triangle per-triangle max-area
       constraints (`refine_by_indicator`, strictly preserving outer boundaries and cavities),
       repeated for `n_adapt` passes (default 2).
    4. Re-solve strictly convex Charbonnier `HiBSO-L1` on the locally adapted mesh T_K.

Approach B — `HiBSOCutModel` (Conforming Local Interface-Aligned Edge-Split Enrichment):
    1. Fit a pilot strictly convex Charbonnier `HiBSO-L1` on T_0.
    2. Identify high-jump / high-gradient interior edges whose incident triangles contain
       enough training observations to resolve a sub-triangle discontinuity.
    3. For each selected interior edge e = (v_p, v_q), project the training observations in
       T+ union T- onto the edge segment and find the 1D 2-means (maximum between-class variance)
       split parameter t* in [0.2, 0.8] when the jump is statistically sharp; split both
       incident triangles strictly conformingly (zero hanging nodes, zero PSLG calls, exact
       preservation of all outer boundaries and cavities!).
    4. Re-solve strictly convex Charbonnier `HiBSO-L1` on the interface-enriched mesh.

MATH_SPEC:
    Both approaches preserve exact strict convexity (for Gaussian rho_g and ridge eps > 0)
    of the coefficient solve on the adapted mesh, preserve domain topology (outer boundary
    and cavities), and respect SO(2) rigid-motion equivariance.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..geometry.mesh_refinement import refine_by_indicator
from ..geometry.triangulation import Mesh
from ..splines.evaluation import point_matrix
from .hibso_l1 import HiBSOL1Config, HiBSOL1Fit, HiBSOL1Model
from .noise_estimators import estimate_noise_pilot_mad


def _triangle_jump_indicator(mesh: Mesh, fit: HiBSOL1Fit) -> np.ndarray:
    """Per-triangle interface indicator combining incident J0 and normalized gradient norm."""
    ie = mesh.interior
    ind = np.zeros(mesh.n_tris, dtype=np.float64)
    tp, tm = mesh.edge_tris[ie, 0], mesh.edge_tris[ie, 1]
    j0 = fit.J0
    np.maximum.at(ind, tp, j0)
    np.maximum.at(ind, tm, j0)
    # Exact centroid gradient norm for any Bernstein-Bezier degree d
    from ..splines import bernstein as bz

    d = fit.cfg.degree
    n_loc = bz.n_local(d)
    G = fit.C.shape[1]
    C_t = fit.C.reshape(mesh.n_tris, n_loc, G)
    db, _ = bz.basis_partials(np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]), d)  # (n_loc, 3)
    dF_db = np.einsum("tlg,lm->tmg", C_t, db)  # (M, 3, G)
    grad = np.einsum("tmg,tmk->tkg", dF_db, mesh.grad_bary)  # (M, 2, G)
    gnorm = np.sqrt(np.mean(np.sum(grad**2, axis=1), axis=1))
    assert np.all(np.isfinite(gnorm)), "Non-finite gradient norm in adaptive indicator"
    s_j = np.max(ind) + 1e-12
    s_g = np.max(gnorm) + 1e-12
    return 0.65 * (ind / s_j) + 0.35 * (gnorm / s_g)


@dataclass
class AdaptiveFitResult:
    fit: HiBSOL1Fit
    mesh: Mesh
    pilot_fit: HiBSOL1Fit
    adapt_history: list[dict]
    total_wall_s: float

    def predict(self, X: np.ndarray, snap: bool = True):
        return self.fit.predict(X, snap=snap)

    @property
    def C(self):
        return self.fit.C

    @property
    def J0(self):
        return self.fit.J0

    @property
    def J1(self):
        return self.fit.J1


class HiBSOAdaptModel:
    """Approach A: Adaptive interface-conforming remeshing + convex Charbonnier HiBSO-L1."""

    def __init__(
        self,
        mesh: Mesh,
        cfg: HiBSOL1Config | None = None,
        n_adapt: int = 2,
        refine_frac: float = 0.22,
        min_angle: float = 25.0,
        use_pilot_mad: bool = False,
        max_tris: int = 6000,
    ):
        self.mesh0 = mesh
        self.cfg = cfg or HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=0.04, alpha1=0.0, noise_scale=True, max_iter=12)
        self.n_adapt = n_adapt
        self.refine_frac = refine_frac
        self.min_angle = min_angle
        self.use_pilot_mad = use_pilot_mad
        self.max_tris = max_tris

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray, snap: bool = True) -> AdaptiveFitResult:
        t0 = time.perf_counter()
        X = np.asarray(X_train, dtype=np.float64)
        Y2 = np.asarray(Y_train, dtype=np.float64)
        if Y2.ndim == 1:
            Y2 = Y2[:, None]

        mesh = self.mesh0
        sigma2 = estimate_noise_pilot_mad(mesh, X, Y2, degree=self.cfg.degree) if self.use_pilot_mad else None
        pilot = HiBSOL1Model(mesh, self.cfg).fit(X, Y2, sigma2=sigma2, snap=snap)
        cur_fit = pilot
        hist: list[dict] = [dict(stage=0, n_tris=mesh.n_tris, n_edges=len(mesh.interior))]

        for step in range(1, self.n_adapt + 1):
            if mesh.n_tris >= self.max_tris:
                break
            ind = _triangle_jump_indicator(mesh, cur_fit)
            try:
                # Cap refinement fraction so triangle count grows gently
                frac = min(self.refine_frac, max(0.05, (self.max_tris - mesh.n_tris) / max(mesh.n_tris, 1)))
                next_mesh = refine_by_indicator(mesh, ind, frac=frac, min_angle=self.min_angle)
                if next_mesh.n_tris <= mesh.n_tris or next_mesh.n_tris > int(1.6 * self.max_tris):
                    break
                # Sanity check: positive areas and no degenerate triangles
                if not np.all(np.isfinite(next_mesh.areas)) or np.min(next_mesh.areas) <= 1e-12:
                    break
                mesh = next_mesh
            except Exception:
                # Preserve last valid conforming mesh on rare Triangle PSLG refusal
                break
            sigma2 = estimate_noise_pilot_mad(mesh, X, Y2, degree=self.cfg.degree) if self.use_pilot_mad else None
            cur_fit = HiBSOL1Model(mesh, self.cfg).fit(X, Y2, sigma2=sigma2, snap=snap)
            hist.append(dict(stage=step, n_tris=mesh.n_tris, n_edges=len(mesh.interior)))

        return AdaptiveFitResult(
            fit=cur_fit,
            mesh=mesh,
            pilot_fit=pilot,
            adapt_history=hist,
            total_wall_s=time.perf_counter() - t0,
        )


def _best_1d_split(vals: np.ndarray, ts: np.ndarray, min_count: int = 3) -> tuple[float, float]:
    """Return (t_star, normalized_variance_reduction) for 1D 2-means split along ts in [0,1]."""
    order = np.argsort(ts)
    ts_s = ts[order]
    vs_s = vals[order]  # (n, G)
    n = len(ts_s)
    if n < 2 * min_count:
        return 0.5, 0.0
    tot_var = float(np.sum((vs_s - vs_s.mean(axis=0, keepdims=True)) ** 2))
    if tot_var <= 1e-12:
        return 0.5, 0.0
    # Vectorized prefix sums for exact between-class variance
    csum = np.vstack([np.zeros((1, vs_s.shape[1])), np.cumsum(vs_s, axis=0)])
    tot = csum[-1]
    best_score, best_t = 0.0, 0.5
    for k in range(min_count, n - min_count + 1):
        t_mid = 0.5 * (ts_s[k - 1] + ts_s[k])
        if t_mid < 0.18 or t_mid > 0.82:
            continue
        m1 = csum[k] / k
        m2 = (tot - csum[k]) / (n - k)
        bcv = (k * (n - k) / n) * float(np.sum((m1 - m2) ** 2))
        score = bcv / tot_var
        if score > best_score:
            best_score = score
            best_t = float(t_mid)
    return best_t, best_score


def conforming_edge_split_mesh(
    mesh: Mesh,
    edge_indices: np.ndarray,
    split_params: dict[int, float],
) -> Mesh:
    """Split a non-conflicting subset of interior edges conformingly (zero hanging nodes).

    For each triangle containing exactly one split edge, replace it with 2 CCW sub-triangles;
    if 2 or 3 edges of a triangle are selected, skip extra splits on that triangle so every
    edge stays well-shaped and strictly conforming without Triangle PSLG calls.
    """
    verts = mesh.verts.tolist()
    tris = mesh.tris.copy()
    new_tris: list[list[int]] = []
    # Map each selected interior edge -> new vertex index (enforce <=1 split edge per triangle!)
    tri_used = np.zeros(mesh.n_tris, dtype=bool)
    edge_new_v: dict[int, int] = {}
    for e in edge_indices:
        tp, tm = int(mesh.edge_tris[e, 0]), int(mesh.edge_tris[e, 1])
        if tm < 0 or tri_used[tp] or tri_used[tm]:
            continue
        t_param = float(np.clip(split_params.get(int(e), 0.5), 0.18, 0.82))
        vp, vq = int(mesh.edges[e, 0]), int(mesh.edges[e, 1])
        p_new = (1.0 - t_param) * mesh.verts[vp] + t_param * mesh.verts[vq]
        vid = len(verts)
        verts.append([float(p_new[0]), float(p_new[1])])
        edge_new_v[int(e)] = vid
        tri_used[tp] = True
        tri_used[tm] = True

    if not edge_new_v:
        return mesh

    # Map each triangle -> (split edge vertex pair, new vertex)
    tri_split: dict[int, tuple[int, int, int]] = {}
    for e, vid in edge_new_v.items():
        vp, vq = int(mesh.edges[e, 0]), int(mesh.edges[e, 1])
        tri_split[int(mesh.edge_tris[e, 0])] = (vp, vq, vid)
        tri_split[int(mesh.edge_tris[e, 1])] = (vp, vq, vid)

    for ti in range(mesh.n_tris):
        if ti not in tri_split:
            new_tris.append([int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])])
        else:
            vp, vq, vm = tri_split[ti]
            tv = [int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])]
            # Find opposite vertex
            opp = [v for v in tv if v != vp and v != vq][0]
            new_tris.append([vp, vm, opp])
            new_tris.append([vm, vq, opp])

    return Mesh(np.asarray(verts, dtype=np.float64), np.asarray(new_tris, dtype=np.int64), mesh.domain)


class HiBSOCutModel:
    """Approach B: Conforming local interface-aligned edge-split enrichment + convex HiBSO-L1.

    Never invokes Shewchuk Triangle after initialization: strictly preserves outer boundaries
    and cavities with zero hanging nodes and zero PSLG segfault risk.
    """

    def __init__(
        self,
        mesh: Mesh,
        cfg: HiBSOL1Config | None = None,
        n_rounds: int = 2,
        top_edge_frac: float = 0.14,
        min_split_score: float = 0.25,
        use_pilot_mad: bool = False,
    ):
        self.mesh0 = mesh
        self.cfg = cfg or HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=0.04, alpha1=0.0, noise_scale=True, max_iter=12)
        self.n_rounds = n_rounds
        self.top_edge_frac = top_edge_frac
        self.min_split_score = min_split_score
        self.use_pilot_mad = use_pilot_mad

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray, snap: bool = True) -> AdaptiveFitResult:
        t0 = time.perf_counter()
        X = np.asarray(X_train, dtype=np.float64)
        Y2 = np.asarray(Y_train, dtype=np.float64)
        if Y2.ndim == 1:
            Y2 = Y2[:, None]

        mesh = self.mesh0
        sigma2 = estimate_noise_pilot_mad(mesh, X, Y2, degree=self.cfg.degree) if self.use_pilot_mad else None
        pilot = HiBSOL1Model(mesh, self.cfg).fit(X, Y2, sigma2=sigma2, snap=snap)
        cur_fit = pilot
        hist: list[dict] = [dict(stage=0, n_tris=mesh.n_tris, n_edges=len(mesh.interior), n_splits=0)]

        for rnd in range(1, self.n_rounds + 1):
            ie = mesh.interior
            j0 = cur_fit.J0
            # Rank interior edges by J0 jump norm (edges straddling an unaligned step!)
            k = max(int(self.top_edge_frac * len(ie)), 1)
            cand_local = np.argsort(j0)[-k:][::-1]
            cand_edges = ie[cand_local]

            loc = mesh.locate(X)
            tri_pts: dict[int, list[int]] = {}
            for idx_p, ti in enumerate(loc):
                if ti >= 0:
                    tri_pts.setdefault(int(ti), []).append(idx_p)

            split_params: dict[int, float] = {}
            selected: list[int] = []
            for e in cand_edges:
                tp, tm = int(mesh.edge_tris[e, 0]), int(mesh.edge_tris[e, 1])
                pts = tri_pts.get(tp, []) + tri_pts.get(tm, [])
                if len(pts) >= 6:
                    vp, vq = mesh.verts[mesh.edges[e, 0]], mesh.verts[mesh.edges[e, 1]]
                    vec = vq - vp
                    len2 = float(np.dot(vec, vec))
                    if len2 <= 1e-12:
                        continue
                    t_proj = ((X[pts] - vp) @ vec) / len2
                    t_star, score = _best_1d_split(Y2[pts], t_proj, min_count=3)
                    if score >= self.min_split_score:
                        split_params[int(e)] = t_star
                        selected.append(int(e))
                else:
                    # Fallback midpoint split on top-jump edge when locally sparse
                    split_params[int(e)] = 0.5
                    selected.append(int(e))

            if not selected:
                break
            next_mesh = conforming_edge_split_mesh(mesh, np.asarray(selected, dtype=np.int64), split_params)
            if next_mesh.n_tris <= mesh.n_tris or np.min(next_mesh.areas) <= 1e-12:
                break
            mesh = next_mesh
            sigma2 = estimate_noise_pilot_mad(mesh, X, Y2, degree=self.cfg.degree) if self.use_pilot_mad else None
            cur_fit = HiBSOL1Model(mesh, self.cfg).fit(X, Y2, sigma2=sigma2, snap=snap)
            hist.append(dict(stage=rnd, n_tris=mesh.n_tris, n_edges=len(mesh.interior), n_splits=(mesh.n_tris - hist[-1]["n_tris"]) // 2))

        return AdaptiveFitResult(
            fit=cur_fit,
            mesh=mesh,
            pilot_fit=pilot,
            adapt_history=hist,
            total_wall_s=time.perf_counter() - t0,
        )
