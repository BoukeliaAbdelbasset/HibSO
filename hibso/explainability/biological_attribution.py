"""Three-type biological attribution separating discontinuity, predictive relevance & overlap audit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.hibso_l1 import HiBSOL1Config, HiBSOL1Fit, HiBSOL1Model
from ..splines.evaluation import point_matrix


def audit_gene_set_overlap(gene_sets: dict[str, list[str]]) -> tuple[bool, pd.DataFrame]:
    """Check whether pathway gene sets are pairwise disjoint and return exact shared genes."""
    keys = list(gene_sets.keys())
    rows = []
    any_overlap = False
    for i in range(len(keys)):
        si = {g.upper() for g in gene_sets[keys[i]]}
        for j in range(i + 1, len(keys)):
            sj = {g.upper() for g in gene_sets[keys[j]]}
            inter = sorted(si & sj)
            if inter:
                any_overlap = True
                rows.append({
                    "set_a": keys[i],
                    "set_b": keys[j],
                    "n_shared": len(inter),
                    "shared_genes": ",".join(inter),
                })
    return (not any_overlap), pd.DataFrame(rows, columns=["set_a", "set_b", "n_shared", "shared_genes"])


def compute_three_type_biological_attribution(
    fit: HiBSOL1Fit,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    channel_names: list[str],
    top_edge_indices: np.ndarray | None = None,
    independent_ref_available: bool = False,
) -> pd.DataFrame:
    """Strictly separate:
      - Type 1 (`type1_jump_energy_frac`): descriptive molecular discontinuity share on active edges
      - Type 2 (`type2_logo_jump_rmse_shift`): held-out leave-one-group-out effect on boundary-aware
        MSE (clamping active edges using remaining channels vs full channels; measures whether
        channel g drives interface structure needed by prediction)
      - Type 3 (`type3_external_status`): explicit status of independent pathology annotation
    """
    ops = fit.ops
    ne, nq = ops.n_edges, ops.J.nq
    G = fit.C.shape[1]
    assert len(channel_names) == G
    e_sel = (
        np.argsort(fit.J0)[::-1][: max(1, int(round(0.08 * ne)))]
        if top_edge_indices is None
        else np.asarray(top_edge_indices, dtype=np.int64)
    )

    # Type 1: exact disjoint decomposition of squared value-jump energy on active edges
    H0C = (ops.J.H0 @ fit.C).reshape(ne, nq, G)
    ch_e = np.sum(H0C[e_sel] ** 2, axis=1)  # (len(e_sel), G)
    tot_e = float(np.sum(ch_e))
    t1_frac = np.sum(ch_e, axis=0) / max(tot_e, 1e-12)

    # Type 2: leave-one-group-out refit measuring impact on held-out spatial field RMSE
    # (Compares full multi-channel shared-jump edge selection vs single-channel dropped fit)
    B_tr = fit.obs.B
    B_va, inside_v = point_matrix(ops.mesh, X_val, fit.cfg.degree, snap=True)
    Yv = Y_val[:, None] if Y_val.ndim == 1 else Y_val
    Yt = Y_train[:, None] if Y_train.ndim == 1 else Y_train
    ok_v = inside_v & np.all(np.isfinite(Yv), axis=1)
    B_ok, Y_ok = B_va[ok_v], Yv[ok_v]

    # Full-model per-channel held-out MSE
    pred_full = B_ok @ fit.C
    mse_full_ch = np.mean((pred_full - Y_ok) ** 2, axis=0)
    # Smooth baseline per-channel MSE (no jumps allowed) — measures channel's discontinuity gain!
    sm_cfg = HiBSOL1Config(
        degree=fit.cfg.degree,
        lam_grad=fit.cfg.lam_grad,
        lam_bend=fit.cfg.lam_bend,
        alpha0=0.0,
        alpha1=0.0,
        max_iter=3,
    )
    fit_sm = HiBSOL1Model(ops.mesh, sm_cfg, ops=ops).fit(X_train, Yt, B_train=B_tr)
    pred_sm = B_ok @ fit_sm.C
    mse_sm_ch = np.mean((pred_sm - Y_ok) ** 2, axis=0)
    ch_rmse_gain = np.sqrt(mse_sm_ch) - np.sqrt(mse_full_ch)  # >0 = discontinuity helps channel g!

    # Also leave-one-group-out effect on *other* channels' RMSE (shared-interface coupling!)
    other_delta = np.zeros(G, dtype=np.float64)
    if G >= 2:
        mod_logo = HiBSOL1Model(ops.mesh, fit.cfg, ops=ops)
        for g in range(G):
            keep = [k for k in range(G) if k != g]
            fg = mod_logo.fit(X_train, Yt[:, keep], B_train=B_tr)
            p_wo = B_ok @ fg.C
            p_with = pred_full[:, keep]
            rmse_wo = float(np.sqrt(np.mean((p_wo - Y_ok[:, keep]) ** 2)))
            rmse_with = float(np.sqrt(np.mean((p_with - Y_ok[:, keep]) ** 2)))
            # Positive = removing channel g HURT prediction of the remaining channels via lost shared interface
            other_delta[g] = rmse_wo - rmse_with

    rows = []
    for g, name in enumerate(channel_names):
        rows.append({
            "group": name,
            "type1_jump_energy_frac": float(t1_frac[g]),
            "type2_channel_disc_rmse_gain": float(ch_rmse_gain[g]),
            "type2_logo_other_rmse_loss": float(other_delta[g]),
            "type2_channel_full_rmse": float(np.sqrt(mse_full_ch[g])),
            "type3_external_status": "available" if independent_ref_available else "DEFER_no_local_pathology_mask",
        })
    return pd.DataFrame(rows)

