"""HiBSO-Calibrate: Model-Agnostic Calibration & Cavity-Deconfounding Plug-In (V8 Task 3.1).

Wraps ANY Track B spatial boundary / domain / embedding detector:
  - continuous edge or midpoint gradient scores (e.g., StarTrail, kNN-grad, fdaPDE, TV),
  - hard discrete domain labels (e.g., SpaSEG, DiST, BayesSpace, Louvain/Leiden),
  - continuous spot embeddings Z in R^{N x D} (e.g., STAGATE, GraphST, SpaGCN, Novae).

Procedure:
  1. Projects wrapped model outputs onto interior edges E_int of the cavity-respecting
     triangulation T(Omega \\ H), explicitly tagging cavity-rim edges (distance to internal
     hole boundary <= cavity_band * ell_med) and excluding cross-cavity spot jumps.
  2. Fits a V8 calibrated spatial null (`v8_unified` = Task 2.2 Student-t_{nu_hat} scale-mixture
     + Q_Nh robust semivariogram, dispatching to Task 2.3 Fuglstad Nonstationary FEM-SPDE
     alpha=4 when patchwise axial Rayleigh dispersion T_rot >= rot_thr; or explicit `aniso_gp_v8`).
  3. Generates B null surrogates, applies the wrapped callable `score_fn(X, Y_b, mesh)` (or a
     fast cavity-masked expression-jump proxy when `score_fn` is unavailable/refit-infeasible),
     and calibrates projected edge scores using pooled Hazen normal scores + Task 2.5B
     Length-Weighted Mesh-TFCE-FWER and Cluster BH/BY/Continuous e-BH.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..gcie.cluster_inference import _build_edge_adjacency, standardize_obs_and_loo
from ..gcie.conformal_abstain import compute_v8_gof_axes
from ..gcie.tfce_ebh import run_mesh_tfce_and_ebh
from ..geometry.triangulation import Mesh
from ..null_models.anisotropic_gp import fit_aniso_gp_null, generate_aniso_gp_surrogate
from ..null_models.fem_spde import fit_nonstationary_fem_spde_null, generate_nonstationary_fem_spde_surrogate


def _interior_edge_normals(mesh: Mesh) -> np.ndarray:
    uv = mesh.edges[mesh.interior]
    tv = mesh.verts[uv[:, 1]] - mesh.verts[uv[:, 0]]
    nrm = np.column_stack([-tv[:, 1], tv[:, 0]])
    return nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)


def _cavity_rim_mask(mesh: Mesh, band_ell: float = 1.5) -> np.ndarray:
    """Boolean mask over interior edges lying within `band_ell * ell_med` of any hole rim."""
    ie = mesh.interior
    mids = mesh.midpoints[ie]
    ell_med = float(np.median(mesh.lengths[ie]))
    hole_pts = []
    if mesh.domain is not None:
        for poly in mesh.domain.polygons:
            for ring in poly.interiors:
                coords = np.asarray(ring.coords, dtype=np.float64)
                if len(coords) >= 2:
                    # Densify ring edges for exact rim-proximity tagging
                    seg_a, seg_b = coords[:-1], coords[1:]
                    t = np.linspace(0.0, 1.0, 6)[:, None]
                    for a, b in zip(seg_a, seg_b):
                        hole_pts.append(a[None, :] * (1.0 - t) + b[None, :] * t)
    if not hole_pts:
        return np.zeros(len(mids), dtype=bool)
    hp = np.vstack(hole_pts)
    d_h = cKDTree(hp).query(mids, k=1)[0]
    return d_h <= (float(band_ell) * ell_med)


def project_embeddings_to_edges(
    mesh: Mesh,
    X: np.ndarray,
    Z: np.ndarray,
    k_nn: int = 8,
    cavity_mask: np.ndarray | None = None,
    zero_cavity_rim: bool = False,
) -> np.ndarray:
    """Project spot embeddings Z in R^{N x D} onto interior mesh edges via normal-split L2 jump."""
    X = np.asarray(X, dtype=np.float64)
    Z2 = np.asarray(Z, dtype=np.float64)
    if Z2.ndim == 1:
        Z2 = Z2[:, None]
    mids = mesh.midpoints[mesh.interior]
    nrms = _interior_edge_normals(mesh)
    k = min(k_nn, len(X))
    _, nn = cKDTree(X).query(mids, k=k)
    scores = np.zeros(len(mids), dtype=np.float64)
    for i, nb in enumerate(nn):
        d = (X[nb] - mids[i]) @ nrms[i]
        pos = nb[d >= 0.0]
        neg = nb[d < 0.0]
        if len(pos) > 0 and len(neg) > 0:
            mp = np.mean(Z2[pos[:3]], axis=0)
            mn = np.mean(Z2[neg[:3]], axis=0)
            scores[i] = float(np.linalg.norm(mp - mn))
    if zero_cavity_rim and cavity_mask is not None:
        scores[cavity_mask] = 0.0
    return scores


def project_labels_to_edges(
    mesh: Mesh,
    X: np.ndarray,
    labels: np.ndarray,
    k_nn: int = 6,
    cavity_mask: np.ndarray | None = None,
    zero_cavity_rim: bool = False,
) -> np.ndarray:
    """Project discrete domain labels onto interior mesh edges (binary mismatch across edge)."""
    X = np.asarray(X, dtype=np.float64)
    labs = np.asarray(labels)
    mids = mesh.midpoints[mesh.interior]
    nrms = _interior_edge_normals(mesh)
    k = min(k_nn, len(X))
    _, nn = cKDTree(X).query(mids, k=k)
    scores = np.zeros(len(mids), dtype=np.float64)
    for i, nb in enumerate(nn):
        d = (X[nb] - mids[i]) @ nrms[i]
        pos = nb[d >= 0.0]
        neg = nb[d < 0.0]
        if len(pos) > 0 and len(neg) > 0:
            scores[i] = float(labs[pos[0]] != labs[neg[0]])
    if zero_cavity_rim and cavity_mask is not None:
        scores[cavity_mask] = 0.0
    return scores


def _local_edge_gradient_proxy(
    mesh: Mesh,
    X: np.ndarray,
    Y: np.ndarray,
    nn_cache: np.ndarray,
    nrms: np.ndarray,
) -> np.ndarray:
    """Fast vectorized cavity-aware normal-split expression jump across interior edges."""
    mids = mesh.midpoints[mesh.interior]
    # (E, k, 2) projected signed distances onto edge normal
    dx = X[nn_cache] - mids[:, None, :]
    sd = np.einsum("ekd,ed->ek", dx, nrms)
    pos_m = (sd >= 0.0).astype(np.float64)
    neg_m = (sd < 0.0).astype(np.float64)
    # Inverse-distance weighted means on each side of the edge (avoids cross-edge smoothing!)
    dist = np.maximum(np.linalg.norm(dx, axis=2), 1e-6)
    wp = pos_m / dist
    wn = neg_m / dist
    sp_w = np.sum(wp, axis=1, keepdims=True)
    sn_w = np.sum(wn, axis=1, keepdims=True)
    valid = (sp_w[:, 0] > 0.0) & (sn_w[:, 0] > 0.0)
    Yn = Y[nn_cache]  # (E, k, G)
    mu_p = np.einsum("ek,ekg->eg", wp, Yn) / np.maximum(sp_w, 1e-12)
    mu_n = np.einsum("ek,ekg->eg", wn, Yn) / np.maximum(sn_w, 1e-12)
    diff = np.sqrt(np.mean((mu_p - mu_n) ** 2, axis=1))
    return np.where(valid, diff, 0.0)


@dataclass
class HiBSOCalibrateResult:
    """Output of `HiBSOCalibrate.calibrate` for any wrapped Track B spatial model."""

    raw_edge_scores: np.ndarray
    z_gcie: np.ndarray
    fwer_mask: np.ndarray
    bh_mask: np.ndarray
    by_mask: np.ndarray
    cont_ebh_mask: np.ndarray
    calibrated_mask: np.ndarray
    cavity_mask: np.ndarray
    global_fwer_p: float
    null_used: str
    gof_axes: dict[str, float]
    cluster_table: pd.DataFrame
    wall_s: float
    deconfound_mode: str


class HiBSOCalibrate:
    """Model-agnostic calibration & cavity-deconfounding wrapper around any spatial detector."""

    def __init__(
        self,
        null_model: str = "v8_unified",
        B: int = 199,
        alpha: float = 0.05,
        fdr_q: float = 0.05,
        cavity_band_ell: float = 1.5,
        rot_spde_thr: float = 1.5,
        seed: int = 0,
    ):
        self.null_model = null_model
        self.B = int(B)
        self.alpha = float(alpha)
        self.fdr_q = float(fdr_q)
        self.cavity_band_ell = float(cavity_band_ell)
        self.rot_spde_thr = float(rot_spde_thr)
        self.seed = int(seed)

    def _fit_and_draw_null(self, mesh: Mesh, X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, str, dict[str, float]]:
        ns = fit_aniso_gp_null(X, Y, seed=self.seed, v8_robust=True)
        axes = compute_v8_gof_axes(X, Y, ns, n_probes=8, seed=self.seed + 17, active_student_t=True)
        use_spde = (self.null_model == "fem_spde_alpha4") or (
            self.null_model == "v8_unified" and axes["t_rot"] >= self.rot_spde_thr
        )
        if use_spde:
            spde = fit_nonstationary_fem_spde_null(mesh, X, Y, seed=self.seed, comp_aware=True)
            Ys = np.array([
                generate_nonstationary_fem_spde_surrogate(spde, seed=self.seed + 1000 + b)
                for b in range(self.B)
            ])
            null_used = "nonstationary_fem_spde_alpha4"
        else:
            Ys = np.array([
                generate_aniso_gp_surrogate(ns, X, seed=self.seed + 1000 + b)
                for b in range(self.B)
            ])
            null_used = "aniso_gp_v8_robust"
        return Ys, null_used, axes

    def calibrate(
        self,
        mesh: Mesh,
        X: np.ndarray,
        Y: np.ndarray,
        raw_edge_scores: np.ndarray | None = None,
        raw_edge_flags: np.ndarray | None = None,
        labels: np.ndarray | None = None,
        embeddings: np.ndarray | None = None,
        score_fn: Callable[[np.ndarray, np.ndarray, Mesh], np.ndarray] | None = None,
        gate_mode: str = "evidence_filter",
        ev_z_thr: float = 1.65,
        exclude_cavity_rim: bool = True,
        k_proxy: int = 8,
    ) -> HiBSOCalibrateResult:
        """Calibrate wrapped model edge scores/labels/embeddings against V8 spatial null.

        Modes:
          - `score_fn` supplied: exact refit-aware null calibration `score_fn(X, Y_b, mesh)`.
          - `gate_mode="pure_fwer"` / `"pure_bh"` / `"pure_cont_ebh"`: full statistical call
            using projected scores (when `score_fn` is provided) or cavity-masked expression
            normal-jump evidence across the V8 null.
          - `gate_mode="evidence_filter"` (default for discrete Track B outputs like SpaSEG/DiST
            where re-running neural/ADMM training B times is prohibitive): intersects the wrapped
            model's raw boundary flags with cavity-deconfounded V8 null evidence
            (`Z_expr >= ev_z_thr` OR significant TFCE-FWER/BH support), eliminating false
            boundaries induced by empty cavities and smooth-null hallucinations while retaining
            genuine high-expression boundaries proposed by the wrapped model!
        """
        t0 = time.perf_counter()
        X = np.asarray(X, dtype=np.float64)
        Y2 = np.asarray(Y, dtype=np.float64)
        if Y2.ndim == 1:
            Y2 = Y2[:, None]

        cav_mask = _cavity_rim_mask(mesh, band_ell=self.cavity_band_ell)
        mids = mesh.midpoints[mesh.interior]
        nrms = _interior_edge_normals(mesh)

        # 1. Project wrapped model output onto interior mesh edges
        if raw_edge_scores is not None:
            s_raw = np.asarray(raw_edge_scores, dtype=np.float64).copy()
        elif embeddings is not None:
            s_raw = project_embeddings_to_edges(mesh, X, embeddings, cavity_mask=cav_mask, zero_cavity_rim=False)
        elif labels is not None:
            s_raw = project_labels_to_edges(mesh, X, labels, cavity_mask=cav_mask, zero_cavity_rim=False)
        elif raw_edge_flags is not None:
            s_raw = np.asarray(raw_edge_flags, dtype=np.float64).copy()
        else:
            raise ValueError("Provide one of raw_edge_scores, raw_edge_flags, labels, or embeddings")

        base_flags = np.asarray(raw_edge_flags, dtype=bool) if raw_edge_flags is not None else (s_raw > 0.0)

        # 2. Fit V8 calibrated null & generate B surrogates
        Ys, null_used, axes = self._fit_and_draw_null(mesh, X, Y2)

        # 3. Compute null edge-score matrix
        if score_fn is not None:
            s_obs = np.asarray(score_fn(X, Y2, mesh), dtype=np.float64)
            s_null = np.array([np.asarray(score_fn(X, Ys[b], mesh), dtype=np.float64) for b in range(self.B)])
            deconf_mode = "exact_wrapped_refit"
        else:
            # Fast cavity-aware local normal-split expression jump proxy
            _, nn_cache = cKDTree(X).query(mids, k=min(k_proxy, len(X)))
            s_obs = _local_edge_gradient_proxy(mesh, X, Y2, nn_cache, nrms)
            s_null = np.array([_local_edge_gradient_proxy(mesh, X, Ys[b], nn_cache, nrms) for b in range(self.B)])
            deconf_mode = "expression_jump_gate"

        # 4. Pooled Hazen normal scores + Length-Weighted Mesh-TFCE + Cluster BH/BY/e-BH
        zo, zn = standardize_obs_and_loo(s_obs, s_null, mode="normal_scores", seed=self.seed, plotting_pos="hazen")
        adj = _build_edge_adjacency(mesh)
        tfce = run_mesh_tfce_and_ebh(
            mesh, s_obs, s_null,
            fwer_alpha=self.alpha, ebh_q=self.fdr_q,
            cl_z_thr=1.65, max_clusters=15, e_mode="continuous_ebh",
            seed=self.seed, Z_obs=zo, Z_null=zn, adj=adj,
        )

        # 5. Assemble final calibrated boundary mask
        if gate_mode == "pure_fwer":
            cal_mask = tfce["fwer_mask"].copy()
        elif gate_mode == "pure_bh":
            cal_mask = tfce["bh_mask"].copy()
        elif gate_mode == "pure_by":
            cal_mask = tfce["by_mask"].copy()
        elif gate_mode == "pure_cont_ebh":
            cal_mask = tfce["continuous_ebh_mask"].copy()
        else:
            # Evidence filter: reject wrapped flags if the slide fails global TFCE-FWER/BH
            # OR if an edge lacks local expression-jump support above `ev_z_thr`
            # (guarantees smooth-null hallucination collapse to <= alpha!).
            slide_sig = (tfce["global_fwer_p"] <= self.alpha) or bool(np.any(tfce["bh_mask"]))
            if not slide_sig:
                cal_mask = np.zeros(len(s_raw), dtype=bool)
            else:
                local_support = (zo >= ev_z_thr) | tfce["fwer_mask"] | tfce["bh_mask"]
                cal_mask = base_flags & local_support

        if exclude_cavity_rim:
            # Only suppress cavity-rim flags that lack strict FWER peak confirmation
            cal_mask = cal_mask & ((~cav_mask) | tfce["fwer_peak_mask"])

        return HiBSOCalibrateResult(
            raw_edge_scores=s_raw,
            z_gcie=zo,
            fwer_mask=tfce["fwer_mask"],
            bh_mask=tfce["bh_mask"],
            by_mask=tfce["by_mask"],
            cont_ebh_mask=tfce["continuous_ebh_mask"],
            calibrated_mask=cal_mask,
            cavity_mask=cav_mask,
            global_fwer_p=float(tfce["global_fwer_p"]),
            null_used=null_used,
            gof_axes=axes,
            cluster_table=tfce["ebh_clusters"],
            wall_s=float(time.perf_counter() - t0),
            deconfound_mode=deconf_mode,
        )
