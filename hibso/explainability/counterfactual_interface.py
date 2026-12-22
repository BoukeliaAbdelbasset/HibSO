"""Counterfactual interface necessity, deletion/insertion faithfulness, and randomization tests.

MATH_SPEC
---------
For a candidate interior edge e (selected strictly from training-fold evidence, never validation
labels), compare two strictly convex coefficient solutions on the same frozen IRLS Hessian A:

  Model A (continuity enforced on e):
      A_cont = A + mu_clamp * ell_e * H0_e^T H0_e   (forces J_e^(0) -> 0)
  Model B (continuity relaxed on e):
      A_rel  = A - d_e * H0_e^T H0_e                (removes e's fitted jump penalty)
      (or A_rel = A when compare_mode="fitted")

Using the Woodbury identity on the rank-n_q operator U = H0_e in R^{n_q x n_dof}:

      (A + delta_w * U^T U)^{-1} rhs = C - V (delta_w^{-1} I + U V)^{-1} (U C),

where V = A^{-1} U^T. Only ONE sparse LU factorization of A is required per slide.

Counterfactual predictive necessity on held-out local validation neighborhood V_e:

      Delta_e = MSE_val(Model A, V_e) - MSE_val(Model B, V_e).

Delta_e > 0 means relaxing continuity across edge e improved held-out prediction under the
stated model. This measures model-faithful predictive necessity, NOT biological causality.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

from ..models.hibso_l1 import HiBSOL1Fit
from ..optimization.coefficient_solver import SPDFactor
from ..splines.evaluation import point_matrix


def _woodbury_update_C(
    fac: SPDFactor,
    C_base: np.ndarray,
    U_sparse: sp.csr_matrix,
    delta_w: float,
) -> np.ndarray:
    """Exact rank-nq Woodbury update solving (A + delta_w * U^T U) C_new = A C_base."""
    if abs(delta_w) < 1e-15:
        return C_base
    Ut = U_sparse.T.toarray()  # (ndof, nq)
    V, _ = fac.solve(Ut)       # (ndof, nq)
    UV = U_sparse @ V          # (nq, nq)
    UC = U_sparse @ C_base     # (nq, G)
    nq = U_sparse.shape[0]
    M = (1.0 / delta_w) * np.eye(nq, dtype=np.float64) + UV
    # Symmetrize minor floating-point asymmetry
    M = 0.5 * (M + M.T)
    sol = np.linalg.solve(M, UC)
    return C_base - V @ sol


def _edge_rows(edge_idx: int, nq: int) -> slice:
    return slice(edge_idx * nq, (edge_idx + 1) * nq)


def _eval_subset_mse(B_val: sp.csr_matrix, Y_val: np.ndarray, C: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    if not np.any(mask):
        return float("nan"), float("nan")
    pred = B_val[mask] @ C
    err2 = (pred - Y_val[mask]) ** 2
    mse = float(np.mean(err2))
    return mse, float(np.sqrt(mse))


def compute_counterfactual_necessity(
    fit: HiBSOL1Fit,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    candidate_edges: np.ndarray | None = None,
    n_top: int = 25,
    n_control: int = 25,
    clamp_mult: float = 1e4,
    radius: float | None = None,
    compare_mode: str = "fitted",
    seed: int = 0,
    dataset: str = "",
    sample: str = "",
) -> pd.DataFrame:
    """Evaluate leakage-free counterfactual necessity Delta_e for training-selected edges + controls."""
    assert fit.final_matrix is not None, "HiBSOL1Fit must retain final_matrix for counterfactual solves"
    Xv = np.asarray(X_val, dtype=np.float64)
    Yv = np.asarray(Y_val, dtype=np.float64)
    if Yv.ndim == 1:
        Yv = Yv[:, None]
    assert Xv.shape[0] == Yv.shape[0] and np.all(np.isfinite(Yv))

    ops = fit.ops
    mesh = ops.mesh
    ne = ops.n_edges
    nq = ops.J.nq
    G = Yv.shape[1]
    g_norm = float(G) if fit.cfg.shared_channels else 1.0
    ie = mesh.interior
    mid = mesh.midpoints[ie]

    B_val, inside_v = point_matrix(mesh, Xv, fit.cfg.degree, snap=True)
    # Only keep finite validation observations inside the mesh
    ok_v = inside_v & np.all(np.isfinite(Yv), axis=1)
    if ok_v.sum() == 0:
        return pd.DataFrame()
    Xv_ok, Yv_ok, B_ok = Xv[ok_v], Yv[ok_v], B_val[ok_v]

    if radius is None:
        # Local neighborhood spanning ~4 mean edge lengths (normalized domain sqrt(|Omega|)=1)
        radius = float(np.clip(4.0 * np.median(ops.ell), 0.06, 0.25))

    rng = np.random.default_rng(seed)
    # Select candidate edges STRICTLY from training-fit jump magnitude J0 (never validation residuals!)
    dist_mat = np.linalg.norm(mid[:, None, :] - Xv_ok[None, :, :], axis=2)  # (ne, N_val)
    n_near = np.sum(dist_mat <= radius, axis=1)
    eligible = np.where(n_near >= 3)[0]
    if len(eligible) == 0:
        eligible = np.arange(ne)

    if candidate_edges is None:
        order = eligible[np.argsort(fit.J0[eligible])[::-1]]
        top_e = order[: min(n_top, len(order))]
        low_pool = order[max(len(top_e), len(order) // 2) :]
        if len(low_pool) > n_control:
            ctrl_e = rng.choice(low_pool, size=n_control, replace=False)
        else:
            ctrl_e = low_pool
        roles = {int(e): "top_jump" for e in top_e}
        for e in ctrl_e:
            roles[int(e)] = "control_low_jump"
        edges_to_eval = np.array(sorted(roles.keys()), dtype=np.int64)
    else:
        edges_to_eval = np.asarray(candidate_edges, dtype=np.int64)
        roles = {int(e): "specified" for e in edges_to_eval}

    # Single sparse LU factorization of the frozen IRLS Hessian
    fac = SPDFactor(fit.final_matrix.tocsc(), fit.cfg.solver)
    C_base = fit.C
    H0 = ops.J.H0.tocsr()

    # Global baseline MSE
    pred_base = B_ok @ C_base
    err2_base = (pred_base - Yv_ok) ** 2
    global_mse_base = float(np.mean(err2_base))

    rows = []
    for e in edges_to_eval:
        e_int = int(e)
        U = H0[_edge_rows(e_int, nq), :]
        w_fit = float((fit.alpha0_eff[e_int] * ops.ell[e_int] * fit.w0[e_int]) / g_norm)
        # Positive clamp delta relative to A_base
        dw_clamp = float(clamp_mult * max(fit.alpha0_eff[e_int], 1e-2) * ops.ell[e_int] / g_norm)
        C_cont = _woodbury_update_C(fac, C_base, U, dw_clamp)

        if compare_mode == "unpenalized" and w_fit > 1e-12:
            try:
                C_rel = _woodbury_update_C(fac, C_base, U, -0.999 * w_fit)
                if not np.all(np.isfinite(C_rel)):
                    C_rel = C_base
            except np.linalg.LinAlgError:
                C_rel = C_base
        else:
            C_rel = C_base

        mask_loc = dist_mat[e_int] <= radius
        mse_cont, rmse_cont = _eval_subset_mse(B_ok, Yv_ok, C_cont, mask_loc)
        mse_rel, rmse_rel = _eval_subset_mse(B_ok, Yv_ok, C_rel, mask_loc)
        mse_g_cont = float(np.mean((B_ok @ C_cont - Yv_ok) ** 2))
        mse_g_rel = float(np.mean((B_ok @ C_rel - Yv_ok) ** 2))

        J0_cont = float(np.sqrt(np.maximum(np.sum((U @ C_cont) ** 2) / g_norm, 0.0)))
        J0_rel = float(np.sqrt(np.maximum(np.sum((U @ C_rel) ** 2) / g_norm, 0.0)))

        delta_loc = mse_cont - mse_rel if np.isfinite(mse_cont) and np.isfinite(mse_rel) else float("nan")
        delta_rmse = rmse_cont - rmse_rel if np.isfinite(rmse_cont) and np.isfinite(rmse_rel) else float("nan")
        delta_glob = mse_g_cont - mse_g_rel

        rows.append({
            "dataset": dataset,
            "sample": sample,
            "edge_idx": e_int,
            "role": roles[e_int],
            "n_local_val": int(mask_loc.sum()),
            "radius": radius,
            "J0_fitted": float(fit.J0[e_int]),
            "J0_clamped": J0_cont,
            "J0_relaxed": J0_rel,
            "mse_local_cont": mse_cont,
            "mse_local_rel": mse_rel,
            "delta_e": delta_loc,
            "delta_rmse_e": delta_rmse,
            "delta_e_global": delta_glob,
            "global_mse_base": global_mse_base,
            "supported": bool(np.isfinite(delta_loc) and delta_loc > 0.0),
        })

    return pd.DataFrame(rows)


def evaluate_deletion_insertion(
    fit: HiBSOL1Fit,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    scores: np.ndarray | None = None,
    fractions: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20, 0.40),
    clamp_mult: float = 1e4,
    seed: int = 0,
) -> pd.DataFrame:
    """Comprehensiveness (deletion) and sufficiency (insertion) faithfulness curves.

    - Deletion / Comprehensiveness: clamp the top-k fraction of scored edges to C^0 continuity;
      larger increase in held-out MSE (delta_del > 0) means the top-scored edges are more necessary.
    - Insertion / Sufficiency: clamp all edges EXCEPT the top-k fraction; smaller gap to the full
      model (gap_ins -> 0) means the top-k edges alone suffice to capture the discontinuity signal.
    """
    assert fit.final_matrix is not None
    Xv = np.asarray(X_val, dtype=np.float64)
    Yv = np.asarray(Y_val, dtype=np.float64)
    if Yv.ndim == 1:
        Yv = Yv[:, None]
    ops = fit.ops
    ne, nq = ops.n_edges, ops.J.nq
    G = Yv.shape[1]
    g_norm = float(G) if fit.cfg.shared_channels else 1.0
    sc = np.asarray(fit.J0 if scores is None else scores, dtype=np.float64)
    order = np.argsort(sc)[::-1]
    rng = np.random.default_rng(seed)

    B_val, inside = point_matrix(ops.mesh, Xv, fit.cfg.degree, snap=True)
    ok = inside & np.all(np.isfinite(Yv), axis=1)
    B_ok, Y_ok = B_val[ok], Yv[ok]
    if Y_ok.shape[0] == 0:
        return pd.DataFrame()

    H0 = ops.J.H0.tocsr()
    A_base = fit.final_matrix.tocsc()
    mse_full = float(np.mean((B_ok @ fit.C - Y_ok) ** 2))
    rhs = A_base @ fit.C

    # Fully continuous reference (clamp all edges)
    clamp_w = clamp_mult * np.maximum(fit.alpha0_eff, 1e-2) * ops.ell / g_norm
    A_all = (A_base + H0.T @ sp.diags(np.repeat(clamp_w, nq)) @ H0).tocsc()
    C_all, _ = SPDFactor(A_all, fit.cfg.solver).solve(rhs)
    mse_all_cont = float(np.mean((B_ok @ C_all - Y_ok) ** 2))
    denom_rec = mse_all_cont - mse_full

    rows = []
    for frac in fractions:
        k = max(1, min(ne, int(round(frac * ne))))
        top_mask = np.zeros(ne, dtype=bool)
        top_mask[order[:k]] = True

        # Deletion: clamp ONLY top-k
        d_del = np.repeat(np.where(top_mask, clamp_w, 0.0), nq)
        A_del = (A_base + H0.T @ sp.diags(d_del) @ H0).tocsc()
        C_del, _ = SPDFactor(A_del, fit.cfg.solver).solve(rhs)
        mse_del = float(np.mean((B_ok @ C_del - Y_ok) ** 2))

        # Insertion (sufficiency): clamp everything EXCEPT top-k
        d_ins = np.repeat(np.where(~top_mask, clamp_w, 0.0), nq)
        A_ins = (A_base + H0.T @ sp.diags(d_ins) @ H0).tocsc()
        C_ins, _ = SPDFactor(A_ins, fit.cfg.solver).solve(rhs)
        mse_ins = float(np.mean((B_ok @ C_ins - Y_ok) ** 2))

        # Matched random-edge deletion control (same k, unbiased uniform draw)
        d_rnd = np.zeros(ne, dtype=bool)
        d_rnd[rng.choice(ne, size=k, replace=False)] = True
        A_rnd = (A_base + H0.T @ sp.diags(np.repeat(np.where(d_rnd, clamp_w, 0.0), nq)) @ H0).tocsc()
        C_rnd, _ = SPDFactor(A_rnd, fit.cfg.solver).solve(rhs)
        mse_rnd = float(np.mean((B_ok @ C_rnd - Y_ok) ** 2))

        rows.append({
            "frac": float(frac),
            "k_edges": int(k),
            "mse_full": mse_full,
            "mse_all_cont": mse_all_cont,
            "mse_deletion": mse_del,
            "mse_insertion": mse_ins,
            "mse_random_del": mse_rnd,
            "comprehensiveness": mse_del - mse_full,
            "comprehensiveness_vs_rand": mse_del - mse_rnd,
            "sufficiency_gap": mse_ins - mse_full,
            "sufficiency_recovery": float((mse_all_cont - mse_ins) / denom_rec) if denom_rec > 1e-6 else float("nan"),
        })
    return pd.DataFrame(rows)


def evaluate_randomization_checks(
    model_cls,
    mesh,
    cfg,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    ref_fit: HiBSOL1Fit,
    seed: int = 0,
) -> dict[str, float]:
    """Adebayo-style model-randomization and label-permutation sanity checks.

    1. Model randomization: randomize spline coefficients C -> verify edge ranking/Delta collapses.
    2. Label permutation: permute Y_train across spatial locations -> refit -> verify Spearman
       correlation between permuted and original edge evidence J0 collapses near 0, and
       held-out counterfactual necessity Delta collapses relative to the true fit.
    """
    rng = np.random.default_rng(seed)
    Y2 = Y_train[:, None] if Y_train.ndim == 1 else Y_train
    perm = rng.permutation(Y2.shape[0])
    fit_perm = model_cls(mesh, cfg).fit(X_train, Y2[perm])

    rho_label = float(spearmanr(ref_fit.J0, fit_perm.J0).statistic)
    # Randomize coefficient matrix preserving norm
    C_rand = rng.standard_normal(ref_fit.C.shape)
    C_rand *= np.linalg.norm(ref_fit.C) / max(np.linalg.norm(C_rand), 1e-12)
    ne, nq = ref_fit.ops.n_edges, ref_fit.ops.J.nq
    G = C_rand.shape[1]
    J0_rand = np.sqrt(np.maximum(((ref_fit.ops.J.H0 @ C_rand) ** 2).reshape(ne, nq, G).sum((1, 2)) / G, 0.0))
    rho_model = float(spearmanr(ref_fit.J0, J0_rand).statistic)

    # Compare top-10% counterfactual deletion comprehensiveness (true vs label-permuted fit)
    di_true = evaluate_deletion_insertion(ref_fit, X_val, Y_val, fractions=(0.08,))
    di_perm = evaluate_deletion_insertion(fit_perm, X_val, Y_val, fractions=(0.08,))
    comp_true = float(di_true["comprehensiveness"].iloc[0]) if len(di_true) else float("nan")
    comp_perm = float(di_perm["comprehensiveness"].iloc[0]) if len(di_perm) else float("nan")

    # Random score deletion using true fit
    rand_scores = rng.random(ne)
    di_rand = evaluate_deletion_insertion(ref_fit, X_val, Y_val, scores=rand_scores, fractions=(0.08,))
    comp_rand = float(di_rand["comprehensiveness"].iloc[0]) if len(di_rand) else float("nan")

    return {
        "spearman_label_perm": rho_label if np.isfinite(rho_label) else 0.0,
        "spearman_model_rand": rho_model if np.isfinite(rho_model) else 0.0,
        "comp_true_8pct": comp_true,
        "comp_label_perm_8pct": comp_perm,
        "comp_rand_scores_8pct": comp_rand,
        "mean_J0_true": float(np.mean(ref_fit.J0)),
        "mean_J0_perm": float(np.mean(fit_perm.J0)),
    }
