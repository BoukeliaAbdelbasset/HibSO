"""Anisotropic FEM-SPDE Matérn (alpha=2) spatial null model (Lindgren-Rue-Lindström 2011).

MATH_SPEC
---------
On a conforming hole-preserving triangulation T with lumped P1 mass matrix
    C = diag(c_i),  c_i = (1/3) sum_{T ni i} |T|,
and anisotropic weak-form stiffness matrix (natural Neumann BCs on outer & cavity rims)
    G_H(i, j) = int_Omega (grad psi_i)^T H_lambda (grad psi_j) dx,
where H_lambda = (1 - lam) R(theta) diag(aspect, 1/aspect) R(theta)^T + lam I is strictly SPD,
define the discrete elliptic SPDE operator
    K(kappa) = kappa^2 C + G_H
and corresponding Galerkin precision matrix (strictly SPD for kappa > 0)
    Q(kappa) = K^T C^{-1} K.

Exact precision-based Gaussian draw (NEVER Q^{-1} z):
    Solve  K u = C^{1/2} z,   z ~ N(0, I).
Then  Cov(u) = K^{-1} C K^{-T} = (K^T C^{-1} K)^{-1} = Q^{-1}  exactly.

Because K and C are block-diagonal across disconnected mesh components, independent
component-wise centering/standardization (`component_aware=True`) guarantees zero
artificial cross-component correlation (unlike global mean-centering).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from ..geometry.triangulation import Mesh
from .anisotropic_gp import _sigma_knn_mad, fit_aniso_gp_null


def assemble_p1_mass_and_stiffness(
    mesh: Mesh,
    H_tensor: np.ndarray | None = None,
) -> tuple[sp.csc_matrix, sp.csc_matrix]:
    """Assemble lumped P1 mass matrix C (diagonal SPD) and anisotropic stiffness G_H (PSD)."""
    nv = mesh.n_verts
    tris = mesh.tris
    areas = mesh.areas
    gb = mesh.grad_bary  # (M, 3, 2)

    if H_tensor is None:
        H = np.eye(2, dtype=np.float64)
    else:
        H = np.asarray(H_tensor, dtype=np.float64)
        assert H.shape == (2, 2) and np.allclose(H, H.T, atol=1e-10)
        eigvals = np.linalg.eigvalsh(H)
        assert float(eigvals.min()) > 0.0, f"H_tensor must be SPD, got min eig {eigvals.min()}"

    # Lumped mass diagonal
    c_diag = np.zeros(nv, dtype=np.float64)
    a3 = areas / 3.0
    for k in range(3):
        np.add.at(c_diag, tris[:, k], a3)
    C_mat = sp.diags(np.maximum(c_diag, 1e-15), format="csc")

    # Anisotropic stiffness G_H: int_T (grad psi_a)^T H (grad psi_b) dx = |T| g_a^T H g_b
    Hg = np.einsum("ij,mkj->mki", H, gb)  # (M, 3, 2)
    rows, cols, vals = [], [], []
    for a in range(3):
        for b in range(3):
            rows.append(tris[:, a])
            cols.append(tris[:, b])
            vals.append(areas * np.sum(gb[:, a, :] * Hg[:, b, :], axis=1))
    G_H = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nv, nv),
        dtype=np.float64,
    ).tocsc()
    G_H = 0.5 * (G_H + G_H.T)
    return C_mat, G_H


def build_anisotropy_tensor(theta: float, aspect: float, shrink_lam: float = 0.1) -> np.ndarray:
    """Regularized SPD anisotropy tensor H_lambda = (1-lam) R diag(a, 1/a) R^T + lam I."""
    a = float(np.clip(aspect, 1.0, 6.0))
    lam = float(np.clip(shrink_lam, 0.0, 1.0))
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    R = np.array([[ct, -st], [st, ct]], dtype=np.float64)
    H_raw = R @ np.diag([a, 1.0 / a]) @ R.T
    H = (1.0 - lam) * H_raw + lam * np.eye(2, dtype=np.float64)
    return 0.5 * (H + H.T)


def _mesh_components(mesh: Mesh) -> tuple[int, np.ndarray]:
    nv = mesh.n_verts
    edges = mesh.edges
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nv, nv)).tocsr()
    return sp.csgraph.connected_components(A, directed=False)


def _point_interp_matrix(mesh: Mesh, X: np.ndarray) -> sp.csr_matrix:
    """Linear barycentric interpolation matrix from mesh vertices to observation coordinates X."""
    from ..splines.evaluation import point_matrix
    B_p1, _ = point_matrix(mesh, X, 1, snap=True)
    # Collapse broken P1 (M * 3) columns onto shared mesh vertex indices (nv)
    M = mesh.n_tris
    col_map = mesh.tris.ravel()  # length M * 3 -> vertex id
    S = sp.coo_matrix(
        (np.ones(M * 3, dtype=np.float64), (np.arange(M * 3), col_map)),
        shape=(M * 3, mesh.n_verts),
    ).tocsr()
    return (B_p1 @ S).tocsr()


@dataclass
class FEMSPDENullModel:
    """Pre-factored anisotropic FEM-SPDE Matérn (alpha=2) null model."""

    kappa: float
    K_lu: spla.SuperLU
    sqrt_c: np.ndarray              # (nv,) diagonal of C^{1/2}
    Interp: sp.csr_matrix           # (N, nv)
    obs_comp: np.ndarray            # (N,) connected component id per observation
    n_comp: int
    comp_aware: bool
    trend: np.ndarray               # (N, G)
    L_gene: np.ndarray              # (G, G)
    nugget_frac: float
    nug_pool: np.ndarray            # (M_keep, G)
    theta: float
    aspect: float
    sigma_knn_obs: float


def fit_fem_spde_null(
    mesh: Mesh,
    X: np.ndarray,
    Y: np.ndarray,
    seed: int = 0,
    shrink_lam: float = 0.15,
    comp_aware: bool = True,
    n_probes: int = 8,
    kappa_bounds: tuple[float, float] = (1.5, 40.0),
) -> FEMSPDENullModel:
    """Fit anisotropic FEM-SPDE Matérn (alpha=2) null calibrated to observed kNN-MAD scale."""
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    N, G = Y2.shape

    # Reuse validated gradient-tensor anisotropy & nugget estimator
    base = fit_aniso_gp_null(X, Y2, seed=seed)
    H = build_anisotropy_tensor(base.theta, base.aspect, shrink_lam=shrink_lam)
    C_mat, G_H = assemble_p1_mass_and_stiffness(mesh, H)
    sqrt_c = np.sqrt(C_mat.diagonal())
    Interp = _point_interp_matrix(mesh, X)

    # Map each observation to its mesh connected component
    n_comp, v_comp = _mesh_components(mesh)
    tree_v = cKDTree(mesh.verts)
    _, nn_v = tree_v.query(X, k=1)
    obs_comp = v_comp[nn_v]

    # Precompute kNN-MAD indices & probe draws
    kk = min(9, N)
    _, idx_knn = cKDTree(X).query(X, k=kk)
    R = Y2 - base.trend
    sig_obs_r = _sigma_knn_mad(X, R, idx_knn)

    rng = np.random.default_rng(seed)
    z_probes = [rng.normal(size=(mesh.n_verts, G)) for _ in range(n_probes)]
    m_pool = len(base.nug_pool)
    nug_probes = [base.nug_pool[rng.integers(0, m_pool, size=N)] for _ in range(n_probes)]
    nug = float(np.clip(base.nugget_frac, 0.0, 0.98))
    sg = float(np.sqrt(max(1.0 - nug, 0.0)))
    sn = float(np.sqrt(max(nug, 0.0)))

    def _standardize_field(F: np.ndarray) -> np.ndarray:
        out = np.empty_like(F)
        if comp_aware and n_comp > 1:
            for cid in range(n_comp):
                m = obs_comp == cid
                if int(m.sum()) >= 2:
                    mu = np.mean(F[m], axis=0, keepdims=True)
                    sd = np.maximum(np.std(F[m], axis=0, keepdims=True), 1e-12)
                    out[m] = (F[m] - mu) / sd
                elif np.any(m):
                    out[m] = 0.0
        else:
            mu = np.mean(F, axis=0, keepdims=True)
            sd = np.maximum(np.std(F, axis=0, keepdims=True), 1e-12)
            out = (F - mu) / sd
        return out

    def _eval_kappa(log_k: float) -> tuple[float, spla.SuperLU]:
        kap = float(np.exp(log_k))
        K = (kap * kap * C_mat + G_H).tocsc()
        lu = spla.splu(K)
        rats = []
        for p in range(n_probes):
            rhs = sqrt_c[:, None] * z_probes[p]
            U = lu.solve(rhs)
            F = _standardize_field(Interp @ U)
            Z = sg * F + sn * nug_probes[p]
            Rs = Z @ base.L_gene.T
            rats.append(_sigma_knn_mad(X, Rs, idx_knn) / max(sig_obs_r, 1e-12))
        return float(np.mean(rats)), lu

    # Monotone bisection: larger kappa -> smaller correlation length -> larger kNN-MAD ratio
    lo, hi = np.log(kappa_bounds[0]), np.log(kappa_bounds[1])
    r_lo, lu_lo = _eval_kappa(lo)
    r_hi, lu_hi = _eval_kappa(hi)
    if 1.0 <= r_lo:
        best_kap, best_lu = float(np.exp(lo)), lu_lo
    elif 1.0 >= r_hi:
        best_kap, best_lu = float(np.exp(hi)), lu_hi
    else:
        best_kap, best_lu = float(np.exp(0.5 * (lo + hi))), lu_hi
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            rm, lum = _eval_kappa(mid)
            best_kap, best_lu = float(np.exp(mid)), lum
            if abs(rm - 1.0) < 0.02:
                break
            if rm < 1.0:
                lo = mid
            else:
                hi = mid

    return FEMSPDENullModel(
        kappa=best_kap,
        K_lu=best_lu,
        sqrt_c=sqrt_c,
        Interp=Interp,
        obs_comp=obs_comp,
        n_comp=int(n_comp),
        comp_aware=comp_aware,
        trend=base.trend,
        L_gene=base.L_gene,
        nugget_frac=nug,
        nug_pool=base.nug_pool,
        theta=base.theta,
        aspect=base.aspect,
        sigma_knn_obs=base.sigma_knn_obs,
    )


def generate_fem_spde_surrogate(model: FEMSPDENullModel, seed: int = 0) -> np.ndarray:
    """Draw one exact precision-based anisotropic FEM-SPDE Matérn surrogate (Cov(u) = Q^{-1})."""
    rng = np.random.default_rng(seed)
    G = model.L_gene.shape[0]
    N_obs = model.Interp.shape[0]
    z = rng.normal(size=(len(model.sqrt_c), G))
    U = model.K_lu.solve(model.sqrt_c[:, None] * z)
    F = model.Interp @ U

    # Component-aware standardization prevents cross-component mean/scale coupling
    out_f = np.empty_like(F)
    if model.comp_aware and model.n_comp > 1:
        for cid in range(model.n_comp):
            m = model.obs_comp == cid
            if int(m.sum()) >= 2:
                mu = np.mean(F[m], axis=0, keepdims=True)
                sd = np.maximum(np.std(F[m], axis=0, keepdims=True), 1e-12)
                out_f[m] = (F[m] - mu) / sd
            elif np.any(m):
                out_f[m] = 0.0
    else:
        mu = np.mean(F, axis=0, keepdims=True)
        sd = np.maximum(np.std(F, axis=0, keepdims=True), 1e-12)
        out_f = (F - mu) / sd

    sg = float(np.sqrt(max(1.0 - model.nugget_frac, 0.0)))
    sn = float(np.sqrt(max(model.nugget_frac, 0.0)))
    nug_draw = model.nug_pool[rng.integers(0, len(model.nug_pool), size=N_obs)]
    R_s = (sg * out_f + sn * nug_draw) @ model.L_gene.T
    Y_s = model.trend + R_s
    assert np.all(np.isfinite(Y_s)), "Non-finite FEM-SPDE surrogate generated"
    return Y_s


# ---------------------------------------------------------------------------
# V8 Task 2.3: Spatially Varying Diffusion-Tensor Galerkin FEM-SPDE (alpha=4, nu=3)
# ---------------------------------------------------------------------------
def assemble_nonstationary_stiffness(
    mesh: Mesh,
    H_tris: np.ndarray,
) -> tuple[sp.csc_matrix, sp.csc_matrix]:
    """Assemble lumped P1 mass C and spatially varying stiffness G_{H(x_T)} (per-triangle SPD H_T)."""
    nv = mesh.n_verts
    tris = mesh.tris
    areas = mesh.areas
    gb = mesh.grad_bary  # (M, 3, 2)
    assert H_tris.shape == (mesh.n_tris, 2, 2)

    c_diag = np.zeros(nv, dtype=np.float64)
    a3 = areas / 3.0
    for k in range(3):
        np.add.at(c_diag, tris[:, k], a3)
    C_mat = sp.diags(np.maximum(c_diag, 1e-15), format="csc")

    Hg = np.einsum("mij,mkj->mki", H_tris, gb)
    rows, cols, vals = [], [], []
    for a in range(3):
        for b in range(3):
            rows.append(tris[:, a])
            cols.append(tris[:, b])
            vals.append(areas * np.sum(gb[:, a, :] * Hg[:, b, :], axis=1))
    G_H = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nv, nv),
        dtype=np.float64,
    ).tocsc()
    G_H = 0.5 * (G_H + G_H.T)
    return C_mat, G_H


def _refine_mesh_once(mesh: Mesh) -> Mesh:
    """Pure-NumPy 1-to-4 triangle midpoint subdivision preserving domain/cavities/components."""
    verts = mesh.verts.tolist()
    edge_mid: dict[tuple[int, int], int] = {}

    def _get_mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        idx = edge_mid.get(key)
        if idx is None:
            idx = len(verts)
            p = 0.5 * (mesh.verts[a] + mesh.verts[b])
            verts.append([float(p[0]), float(p[1])])
            edge_mid[key] = idx
        return idx

    new_tris = []
    for a, b, c in mesh.tris:
        ia, ib, ic = int(a), int(b), int(c)
        ab = _get_mid(ia, ib)
        bc = _get_mid(ib, ic)
        ca = _get_mid(ic, ia)
        new_tris.append((ia, ab, ca))
        new_tris.append((ab, ib, bc))
        new_tris.append((ca, bc, ic))
        new_tris.append((ab, bc, ca))
    return Mesh(np.asarray(verts, dtype=np.float64), np.asarray(new_tris, dtype=np.int64), domain=mesh.domain)


def _rms_diff_scale(Y: np.ndarray, idx_k: np.ndarray) -> float:
    """RMS pairwise difference across k nearest neighbors (matches L2/p95 gradient energy)."""
    d = Y[:, None, :] - Y[idx_k[:, 1:]]
    return float(np.sqrt(np.mean(d * d)))


def estimate_triangle_diffusion_tensors(
    mesh: Mesh,
    X: np.ndarray,
    R: np.ndarray,
    H_global: np.ndarray,
    k_struct: int = 35,
    rho_max: float = 5.0,
    shrink_lam: float = 0.15,
) -> np.ndarray:
    """Fuglstad full inverse local gradient-covariance SPD diffusion tensors H_lambda(x_T).

    Captures BOTH spatially rotating anisotropy orientation AND varying local correlation length.
    """
    N, G = R.shape
    M = mesh.n_tris
    kg = min(13, N)
    _, nn_g = cKDTree(X).query(X, k=kg)
    nb = nn_g[:, 1:]
    dx = X[nb] - X[:, None, :]
    sc = np.maximum(np.std(dx, axis=(1, 2), keepdims=True), 1e-9)
    D = np.concatenate([np.ones((N, kg - 1, 1)), dx / sc], axis=2)
    DTD = np.einsum("nki,nkj->nij", D, D)
    DTD[:, 0, 0] += 1e-8
    DTD[:, 1, 1] += 1e-3
    DTD[:, 2, 2] += 1e-3
    Rs = R / np.maximum(np.std(R, axis=0, keepdims=True), 1e-9)
    bw = np.linalg.solve(DTD, np.einsum("nki,nkg->nig", D, Rs[nb]))
    g_phys = bw[:, 1:3, :] / sc  # (N, 2, G)
    S_pt = np.einsum("nig,njg->nij", g_phys, g_phys) / max(G, 1)  # (N, 2, 2)

    centroids = np.mean(mesh.verts[mesh.tris], axis=1)  # (M, 2)
    ks = min(k_struct, N)
    _, nn_t = cKDTree(X).query(centroids, k=ks)
    S_tri = np.mean(S_pt[nn_t], axis=1)  # (M, 2, 2)

    dets = np.array([max(float(np.linalg.det(0.5 * (s + s.T))), 1e-8) for s in S_tri], dtype=np.float64)
    s_med = float(np.median(np.sqrt(dets)))
    H_tris = np.empty((M, 2, 2), dtype=np.float64)
    lam = float(np.clip(shrink_lam, 0.0, 1.0))
    for m in range(M):
        Sm = 0.5 * (S_tri[m] + S_tri[m].T)
        ev, evec = np.linalg.eigh(Sm)
        # H_loc = s_med * S_m^{-1} -> long axis aligned with smallest gradient eigenvalue ev[0]
        h_long = float(np.clip(s_med / max(float(ev[0]), 1e-6), 0.08, 12.0))
        h_short = float(np.clip(s_med / max(float(ev[1]), 1e-6), 0.04, 8.0))
        H_loc = evec @ np.diag([h_long, h_short]) @ evec.T
        Hm = (1.0 - lam) * H_loc + lam * H_global
        H_tris[m] = 0.5 * (Hm + Hm.T)
    return H_tris


@dataclass
class NonstationaryFEMSPDEModel:
    """Pre-factored spatially varying diffusion-tensor Galerkin FEM-SPDE (alpha=4, nu=3)."""

    kappa: float
    K_lu: spla.SuperLU
    c_diag: np.ndarray
    sqrt_c: np.ndarray
    pt_sd: np.ndarray
    Interp: sp.csr_matrix
    obs_comp: np.ndarray
    n_comp: int
    comp_aware: bool
    trend: np.ndarray
    L_gene: np.ndarray
    nugget_frac: float
    nug_pool: np.ndarray
    sigma_knn_obs: float
    nu_hat: float = float("inf")


def fit_nonstationary_fem_spde_null(
    mesh: Mesh,
    X: np.ndarray,
    Y: np.ndarray,
    seed: int = 0,
    k_struct: int = 35,
    rho_max: float = 5.0,
    shrink_lam: float = 0.15,
    comp_aware: bool = True,
    n_probes: int = 10,
    kappa_bounds: tuple[float, float] = (1.0, 80.0),
) -> NonstationaryFEMSPDEModel:
    """Fit smooth alpha=4 (nu=3) Fuglstad spatially varying diffusion-tensor FEM-SPDE null.

    Refines coarse meshes once (1-to-4 midpoint subdivision) and applies pointwise marginal
    variance normalization `pt_sd` to eliminate Neumann boundary variance inflation.
    """
    X = np.asarray(X, dtype=np.float64)
    Y2 = np.asarray(Y, dtype=np.float64)
    if Y2.ndim == 1:
        Y2 = Y2[:, None]
    N, G = Y2.shape

    mesh_aux = _refine_mesh_once(mesh) if mesh.n_tris < 1200 else mesh
    base = fit_aniso_gp_null(X, Y2, seed=seed, v8_robust=False)
    H_glob = build_anisotropy_tensor(base.theta, base.aspect, shrink_lam=0.05)
    H_tris = estimate_triangle_diffusion_tensors(
        mesh_aux, X, Y2 - base.trend, H_glob, k_struct=k_struct, rho_max=rho_max, shrink_lam=shrink_lam,
    )
    C_mat, G_H = assemble_nonstationary_stiffness(mesh_aux, H_tris)
    c_diag = C_mat.diagonal()
    sqrt_c = np.sqrt(c_diag)
    Interp = _point_interp_matrix(mesh_aux, X)
    n_comp, v_comp = _mesh_components(mesh_aux)
    _, nn_v = cKDTree(mesh_aux.verts).query(X, k=1)
    obs_comp = v_comp[nn_v]

    _, idx_knn = cKDTree(X).query(X, k=min(9, N))
    sig_obs_r = _rms_diff_scale(Y2 - base.trend, idx_knn)
    rng = np.random.default_rng(seed)
    z_probes = [rng.normal(size=(mesh_aux.n_verts, G)) for _ in range(n_probes)]
    m_pool = len(base.nug_pool)
    nug_probes = [base.nug_pool[rng.integers(0, m_pool, size=N)] for _ in range(n_probes)]
    nug = float(np.clip(base.nugget_frac, 0.0, 0.98))
    sg, sn = float(np.sqrt(max(1.0 - nug, 0.0))), float(np.sqrt(max(nug, 0.0)))

    def _std(F: np.ndarray) -> np.ndarray:
        if comp_aware and n_comp > 1:
            out = np.empty_like(F)
            for cid in range(n_comp):
                m = obs_comp == cid
                if int(m.sum()) >= 2:
                    out[m] = (F[m] - F[m].mean(0, keepdims=True)) / np.maximum(F[m].std(0, keepdims=True), 1e-12)
                elif np.any(m):
                    out[m] = 0.0
            return out
        return (F - F.mean(0, keepdims=True)) / np.maximum(F.std(0, keepdims=True), 1e-12)

    def _draw_raw(lu: spla.SuperLU, z: np.ndarray) -> np.ndarray:
        W = lu.solve(np.asfortranarray(sqrt_c[:, None] * z, dtype=np.float64))
        U = lu.solve(np.asfortranarray(c_diag[:, None] * W, dtype=np.float64))
        return Interp @ U

    def _eval(log_k: float) -> tuple[float, spla.SuperLU]:
        kap = float(np.exp(log_k))
        lu = spla.splu((kap * kap * C_mat + G_H).tocsc(), permc_spec="MMD_ATA", options=dict(SymmetricMode=True))
        Fs = np.array([_draw_raw(lu, z_probes[p]) for p in range(n_probes)])
        pt_sd_c = np.maximum(np.sqrt(np.mean(Fs * Fs, axis=(0, 2))), 1e-12)[:, None]
        rats = []
        for p in range(n_probes):
            F = _std(Fs[p] / pt_sd_c)
            Rs = (sg * F + sn * nug_probes[p]) @ base.L_gene.T
            rats.append(_rms_diff_scale(Rs, idx_knn) / max(sig_obs_r, 1e-12))
        return float(np.mean(rats)), lu

    lo, hi = np.log(kappa_bounds[0]), np.log(kappa_bounds[1])
    r_lo, lu_lo = _eval(lo)
    r_hi, lu_hi = _eval(hi)
    if 1.0 <= r_lo:
        best_kap, best_lu = float(np.exp(lo)), lu_lo
    elif 1.0 >= r_hi:
        best_kap, best_lu = float(np.exp(hi)), lu_hi
    else:
        best_kap, best_lu = float(np.exp(0.5 * (lo + hi))), lu_hi
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            rm, lum = _eval(mid)
            best_kap, best_lu = float(np.exp(mid)), lum
            if abs(rm - 1.0) < 0.02:
                break
            if rm < 1.0:
                lo = mid
            else:
                hi = mid

    # Finalize pointwise marginal std from 40 vectorized probe draws (removes boundary inflation)
    F40 = _draw_raw(best_lu, np.random.default_rng(seed + 99).normal(size=(mesh_aux.n_verts, 40)))
    pt_sd = np.maximum(np.sqrt(np.mean(F40 * F40, axis=1, keepdims=True)), 1e-12)

    return NonstationaryFEMSPDEModel(
        kappa=best_kap, K_lu=best_lu, c_diag=c_diag, sqrt_c=sqrt_c, pt_sd=pt_sd,
        Interp=Interp, obs_comp=obs_comp, n_comp=int(n_comp), comp_aware=comp_aware,
        trend=base.trend, L_gene=base.L_gene, nugget_frac=nug, nug_pool=base.nug_pool,
        sigma_knn_obs=base.sigma_knn_obs, nu_hat=base.nu_hat,
    )


def generate_nonstationary_fem_spde_surrogate(model: NonstationaryFEMSPDEModel, seed: int = 0) -> np.ndarray:
    """Draw one alpha=4 (nu=3) pointwise-normalized spatially varying FEM-SPDE surrogate."""
    rng = np.random.default_rng(seed)
    G = model.L_gene.shape[0]
    N_obs = model.Interp.shape[0]
    z = rng.normal(size=(len(model.sqrt_c), G))
    W = model.K_lu.solve(np.asfortranarray(model.sqrt_c[:, None] * z, dtype=np.float64))
    U = model.K_lu.solve(np.asfortranarray(model.c_diag[:, None] * W, dtype=np.float64))
    F = (model.Interp @ U) / model.pt_sd
    out_f = np.empty_like(F)
    if model.comp_aware and model.n_comp > 1:
        for cid in range(model.n_comp):
            m = model.obs_comp == cid
            if int(m.sum()) >= 2:
                out_f[m] = (F[m] - F[m].mean(0, keepdims=True)) / np.maximum(F[m].std(0, keepdims=True), 1e-12)
            elif np.any(m):
                out_f[m] = 0.0
    else:
        out_f = (F - F.mean(0, keepdims=True)) / np.maximum(F.std(0, keepdims=True), 1e-12)
    sg = float(np.sqrt(max(1.0 - model.nugget_frac, 0.0)))
    sn = float(np.sqrt(max(model.nugget_frac, 0.0)))
    nd = model.nug_pool[rng.integers(0, len(model.nug_pool), size=N_obs)]
    return model.trend + (sg * out_f + sn * nd) @ model.L_gene.T
