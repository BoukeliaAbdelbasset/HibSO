#!/usr/bin/env python3
"""Isolated Python worker executing official STAGATE_pyG, GraphST, and SpaGCN (expression+coords).

Run strictly with `.venv_baselines/bin/python` so DASSO's primary `.venv` stays untouched.
Usage:
    .venv_baselines/bin/python scripts/run_phase2_py_baselines.py <method> <in_npz> <out_npz>
"""
from __future__ import annotations

import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import scanpy as sc
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge


def _edge_scores_from_labels(X: np.ndarray, labels: np.ndarray, mids: np.ndarray) -> np.ndarray:
    """Map discrete spatial domain boundaries to mesh interior edge midpoints via 1-NN boundary indicator."""
    tree = cKDTree(X)
    _, idx = tree.query(mids, k=min(4, len(X)))
    labs_nb = labels[idx]
    # Fraction of differing neighbor pairs around each interior edge midpoint (0 = interior, 1 = crisp border)
    return (np.max(labs_nb, axis=1) != np.min(labs_nb, axis=1)).astype(np.float64)


def _edge_scores_from_recon(X_tr: np.ndarray, Z_tr: np.ndarray, mids: np.ndarray) -> np.ndarray:
    """Continuous gradient magnitude proxy at edge midpoints from two closest training nodes."""
    tree = cKDTree(X_tr)
    d, idx = tree.query(mids, k=min(4, len(X_tr)))
    # Variance of embedding across 4 nearest spots around edge midpoint
    zn = Z_tr[idx]  # (E, 4, D)
    return np.sqrt(np.mean(np.var(zn, axis=1), axis=1))


def run_stagate(X_all, Y_all, tr_idx, te_idx, mids, n_clusters=6, n_epochs=250):
    import STAGATE_pyG

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adata = ad.AnnData(X=Y_all.astype(np.float32))
    adata.obsm["spatial"] = X_all.astype(np.float64)
    # Build spatial graph with k_cutoff=8 (adaptive across Visium/Xenium/synthetic densities)
    STAGATE_pyG.Cal_Spatial_Net(adata, k_cutoff=8, model="KNN", verbose=False)
    STAGATE_pyG.Stats_Spatial_Net(adata)
    adata = STAGATE_pyG.train_STAGATE(
        adata, hidden_dims=[min(64, max(16, Y_all.shape[1] * 8)), min(16, max(4, Y_all.shape[1]))],
        n_epochs=n_epochs, lr=1e-3, device=device, verbose=False, random_seed=0,
    )
    emb = np.asarray(adata.obsm["STAGATE"], dtype=np.float64)
    # Inductive prediction strictly from training spots (no test-label leakage!)
    reg = Ridge(alpha=1.0).fit(emb[tr_idx], Y_all[tr_idx])
    pred_te = reg.predict(emb[te_idx])
    # Label clustering for boundary concordance
    labs = KMeans(n_clusters=min(n_clusters, max(2, len(X_all) // 25)), n_init=5, random_state=0).fit_predict(emb)
    e_score = _edge_scores_from_recon(X_all[tr_idx], emb[tr_idx], mids)
    e_bdy = _edge_scores_from_labels(X_all, labs, mids)
    return pred_te, e_score, e_bdy, labs, float(time.perf_counter() - t0)


def run_graphst(X_all, Y_all, tr_idx, te_idx, mids, n_clusters=6, n_epochs=250):
    from GraphST import GraphST

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adata = ad.AnnData(X=np.maximum(Y_all - Y_all.min(axis=0, keepdims=True), 0.0).astype(np.float32))
    adata.obsm["spatial"] = X_all.astype(np.float64)
    adata.var["highly_variable"] = True
    adata.obsm["feat"] = Y_all.astype(np.float32)
    adata.obsm["feat_a"] = Y_all[np.random.default_rng(0).permutation(len(Y_all))].astype(np.float32)
    model = GraphST.GraphST(adata, device=device, epochs=n_epochs, dim_output=min(16, max(4, Y_all.shape[1])), random_seed=0)
    # Bypass GraphST's count-specific HVG/log1p overwrite while preserving its exact graph/contrastive setup
    adata.obsm["feat"] = Y_all.astype(np.float32)
    adata.obsm["feat_a"] = Y_all[np.random.default_rng(0).permutation(len(Y_all))].astype(np.float32)
    model.features = torch.FloatTensor(adata.obsm["feat"]).to(device)
    model.features_a = torch.FloatTensor(adata.obsm["feat_a"]).to(device)
    model.dim_input = model.features.shape[1]
    adata_out = model.train()
    emb = np.asarray(adata_out.obsm["emb"], dtype=np.float64)
    reg = Ridge(alpha=1.0).fit(emb[tr_idx], Y_all[tr_idx])
    pred_te = reg.predict(emb[te_idx])
    labs = KMeans(n_clusters=min(n_clusters, max(2, len(X_all) // 25)), n_init=5, random_state=0).fit_predict(emb)
    e_score = _edge_scores_from_recon(X_all[tr_idx], emb[tr_idx], mids)
    e_bdy = _edge_scores_from_labels(X_all, labs, mids)
    return pred_te, e_score, e_bdy, labs, float(time.perf_counter() - t0)


def run_spagcn(X_all, Y_all, tr_idx, te_idx, mids, n_clusters=6):
    import SpaGCN as spg

    t0 = time.perf_counter()
    adata = ad.AnnData(X=Y_all.astype(np.float32))
    adata.obsm["spatial"] = X_all.astype(np.float64)
    x_arr = X_all[:, 0].astype(np.float64)
    y_arr = X_all[:, 1].astype(np.float64)
    adj = spg.calculate_adj_matrix(x=x_arr, y=y_arr, histology=False)
    p = 0.5
    # Cap l search cleanly on irregular normalized [0,1]^2 coordinates
    l_val = spg.search_l(p, adj, start=0.01, end=2.0, tol=0.02, max_run=40)
    if l_val is None or not np.isfinite(l_val):
        l_val = float(np.median(adj[adj > 0])) if np.any(adj > 0) else 0.1
    n_cl = min(n_clusters, max(2, len(X_all) // 25))
    n_pcs = min(50, Y_all.shape[1])
    clf = spg.SpaGCN()
    clf.set_l(l_val)
    clf.train(adata, adj, num_pcs=n_pcs, init_spa=True, init="kmeans", n_clusters=n_cl, tol=5e-3, lr=0.05, max_epochs=150)
    y_pred, prob = clf.predict()
    labs = np.asarray(y_pred, dtype=int)
    prob = np.asarray(prob, dtype=np.float64)
    pred_te = np.full((len(te_idx), Y_all.shape[1]), np.nan, dtype=np.float64)  # Segmentation model, no continuous pred
    e_score = _edge_scores_from_recon(X_all[tr_idx], prob[tr_idx], mids)
    e_bdy = _edge_scores_from_labels(X_all, labs, mids)
    return pred_te, e_score, e_bdy, labs, float(time.perf_counter() - t0)


def main() -> None:
    method, in_npz, out_npz = sys.argv[1], sys.argv[2], sys.argv[3]
    d = np.load(in_npz)
    X_all = d["X"]
    Y_all = d["Y"]
    tr_idx = d["tr_idx"]
    te_idx = d["te_idx"]
    mids = d["mids"]
    n_cl = int(d["n_clusters"])
    n_ep = int(d["n_epochs"]) if "n_epochs" in d else 200

    if method == "stagate":
        pred_te, e_score, e_bdy, labs, rt = run_stagate(X_all, Y_all, tr_idx, te_idx, mids, n_cl, n_ep)
    elif method == "graphst":
        pred_te, e_score, e_bdy, labs, rt = run_graphst(X_all, Y_all, tr_idx, te_idx, mids, n_cl, n_ep)
    elif method == "spagcn":
        pred_te, e_score, e_bdy, labs, rt = run_spagcn(X_all, Y_all, tr_idx, te_idx, mids, n_cl)
    else:
        raise ValueError(f"Unknown method: {method}")

    np.savez_compressed(out_npz, pred_te=pred_te, edge_score=e_score, edge_bdy=e_bdy, labels=labs, runtime_s=np.array([rt]))


if __name__ == "__main__":
    main()

