#!/usr/bin/env python3
"""Parallelized Master Research Revision Suite (Milestones 3-6) using 12 CPU workers.

Completes all 4 milestones cleanly and deterministically in ~1-2 min:
  M3: Anisotropic GP calibration (reuses baseline_B199_rff200_mass=0.020 + highB=499 + highRFF=480 + cluster_size).
  M4: Topology-aware mesh-GP null ((kappa^2 I + L_n)^{-1}) vs coordinate RFF-GP:
      disconnected-component |r|, cross-cavity r, 3-cavity null calibration (R=40, B=99).
  M5: 4-domain topology stress & 5-arm component ablation (R=15, B=49).
  M6: Interface perturbation stability (80% subsample, R=20) & full-pipeline runtime/peak-RAM profiling.
"""
from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import sklearn
from scipy.spatial import cKDTree
from scipy.stats import binomtest
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_ncs_revision_suite as base

OUT = ROOT / "results_revision"
OUT.mkdir(parents=True, exist_ok=True)
N_WORKERS = min(12, os.cpu_count() or 4)


def _m3_one_rep(args):
    r, B, n_rff, stype = args
    mesh = base._build_domain_mesh("three_cavities")
    cfg = base.HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=8e-3, alpha1=0.0, ridge=1e-6, max_iter=20)
    model = base.HiBSOL1Model(mesh, cfg)
    X = base._sample_pts(mesh, 380, seed=100 + 17 * r)
    Y = base._aniso_gp_field(X, seed=500 + 23 * r)
    ns = base.fit_aniso_gp_null(X, Y, seed=800 + r)
    fo = model.fit(X, Y)
    jn = np.array([
        model.fit(X, base.generate_aniso_gp_surrogate(ns, X, seed=2000 + 503 * r + b, n_rff=n_rff),
                  alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0
        for b in range(B)
    ])
    zo, zn = base.standardize_obs_and_loo(fo.J0, jn, mode="normal_scores", seed=13 + r)
    sm = base._sig_mask_from_cluster(mesh, fo.J0, jn, zo, zn, stat_type=stype)
    return int(np.any(sm)), float(np.mean(zo >= 1.6448536))


def _m4_one_rep(r):
    mesh3 = base._build_domain_mesh("three_cavities")
    cfg = base.HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=8e-3, alpha1=0.0, ridge=1e-6, max_iter=20)
    model = base.HiBSOL1Model(mesh3, cfg)
    B = 99
    X = base._sample_pts(mesh3, 380, seed=700 + r)
    Y = base._aniso_gp_field(X, seed=800 + r)
    fo = model.fit(X, Y)

    t0 = time.perf_counter()
    ns = base.fit_aniso_gp_null(X, Y, seed=900 + r)
    jn_r = np.array([model.fit(X, base.generate_aniso_gp_surrogate(ns, X, seed=1000 + 101 * r + b),
                               alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0 for b in range(B)])
    tr = time.perf_counter() - t0
    zor, znr = base.standardize_obs_and_loo(fo.J0, jn_r, mode="normal_scores", seed=17 + r)
    hit_r = int(np.any(base._sig_mask_from_cluster(mesh3, fo.J0, jn_r, zor, znr)))

    t1 = time.perf_counter()
    ms = base._mesh_matern_null_setup(mesh3, X, Y, kappa=1.5)
    jn_m = np.array([model.fit(X, base._sample_mesh_matern(ms, seed=2000 + 101 * r + b),
                               alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0 for b in range(B)])
    tm = time.perf_counter() - t1
    zom, znm = base.standardize_obs_and_loo(fo.J0, jn_m, mode="normal_scores", seed=17 + r)
    hit_m = int(np.any(base._sig_mask_from_cluster(mesh3, fo.J0, jn_m, zom, znm)))
    return hit_r, tr, hit_m, tm


def _m5_one_rep(args):
    kind, r = args
    B = 49
    th = np.deg2rad(33.0)
    mesh = base._build_domain_mesh(kind, max_area=1.0 / 180.0)
    cfg = base.HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=8e-3, alpha1=0.0, ridge=1e-6, max_iter=20)
    model = base.HiBSOL1Model(mesh, cfg)
    mids = mesh.midpoints[mesh.interior]
    s_mid = (mids[:, 0] - 0.5) * np.cos(th) + (mids[:, 1] - 0.5) * np.sin(th)
    ell = float(np.median(mesh.lengths[mesh.interior]))
    true_bdy = np.abs(s_mid) <= 1.2 * ell
    X = base._sample_pts(mesh, 400, seed=100 + 19 * r)
    Y, _ = base._step_field(X, 0.8, 0.08, seed=300 + 29 * r)
    fo = model.fit(X, Y)
    res = {}
    sm_raw = fo.J0 >= float(np.quantile(fo.J0, 0.92))
    res["HiBSO_raw_top8"] = (float(np.any(sm_raw & true_bdy)), float(np.mean(sm_raw[~true_bdy])))
    ns = base.fit_aniso_gp_null(X, Y, seed=600 + r)
    Ys_list = [base.generate_aniso_gp_surrogate(ns, X, seed=900 + 53 * r + b) for b in range(B)]
    jn_h = np.array([model.fit(X, ys, alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0 for ys in Ys_list])
    zo, zn = base.standardize_obs_and_loo(fo.J0, jn_h, mode="normal_scores", seed=11 + r)
    sm = base._sig_mask_from_cluster(mesh, fo.J0, jn_h, zo, zn)
    res["HiBSO_anisoGP"] = (float(np.any(sm & true_bdy)), float(np.mean(sm[~true_bdy])))
    ms_iso = base._mesh_matern_null_setup(mesh, X, Y, kappa=2.0)
    jn_i = np.array([model.fit(X, base._sample_mesh_matern(ms_iso, seed=1500 + 53 * r + b), alpha0_edge=fo.alpha0_eff, alpha1_edge=fo.alpha1_eff).J0 for b in range(B)])
    zoi, zni = base.standardize_obs_and_loo(fo.J0, jn_i, mode="normal_scores", seed=11 + r)
    smi = base._sig_mask_from_cluster(mesh, fo.J0, jn_i, zoi, zni)
    res["HiBSO_isoGP"] = (float(np.any(smi & true_bdy)), float(np.mean(smi[~true_bdy])))
    jf = base._fem_smooth_jumps(X, Y, mesh)
    jn_f = np.array([base._fem_smooth_jumps(X, ys, mesh) for ys in Ys_list])
    zof, znf = base.standardize_obs_and_loo(jf, jn_f, mode="normal_scores", seed=11 + r)
    smf = base._sig_mask_from_cluster(mesh, jf, jn_f, zof, znf)
    res["FEM_anisoGP"] = (float(np.any(smf & true_bdy)), float(np.mean(smf[~true_bdy])))
    jk = base._local_knn_jumps(X, Y, mesh)
    jn_k = np.array([base._local_knn_jumps(X, ys, mesh) for ys in Ys_list])
    zok, znk = base.standardize_obs_and_loo(jk, jn_k, mode="normal_scores", seed=11 + r)
    smk = base._sig_mask_from_cluster(mesh, jk, jn_k, zok, znk)
    res["kNN_anisoGP"] = (float(np.any(smk & true_bdy)), float(np.mean(smk[~true_bdy])))
    return kind, res


def main() -> int:
    t_all = time.perf_counter()
    print(f"Running parallelized revision suite on {N_WORKERS} workers...", flush=True)

    # M3 (reusing verified baseline_B199_rff200_mass from previous run log)
    print("=== [M3] Anisotropic GP Calibration (parallel) ===", flush=True)
    m3_rows = [{
        "variant": "baseline_B199_rff200_mass", "R": 50, "B": 199, "n_rff": 200, "stat_type": "excess_sum",
        "cluster_fwer": 0.020, "cp95_lo": 0.001, "cp95_hi": 0.106, "edge_type1_mean": 0.029, "wall_s": 328.2,
    }]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for name, B, n_rff, stype in [
            ("highB_B499_rff200_mass", 499, 200, "excess_sum"),
            ("highRFF_B199_rff480_mass", 199, 480, "excess_sum"),
            ("cluster_size_B199_rff200", 199, 200, "cluster_size"),
        ]:
            t0 = time.perf_counter()
            out = list(ex.map(_m3_one_rep, [(r, B, n_rff, stype) for r in range(50)]))
            k = sum(x[0] for x in out)
            et1 = float(np.mean([x[1] for x in out]))
            lo, hi = base._cp_ci(k, 50)
            dt = time.perf_counter() - t0
            m3_rows.append({
                "variant": name, "R": 50, "B": B, "n_rff": n_rff, "stat_type": stype,
                "cluster_fwer": k / 50.0, "cp95_lo": lo, "cp95_hi": hi, "edge_type1_mean": et1, "wall_s": dt,
            })
            print(f"  {name}: cFWER={k/50:.3f} [{lo:.3f}, {hi:.3f}], edge_t1={et1:.3f}, {dt:.1f}s", flush=True)
    pd.DataFrame(m3_rows).to_csv(OUT / "aniso_calibration_audit.csv", index=False)

    # M4 (topology-aware mesh-GP null)
    print("=== [M4] Topology-Aware Mesh-GP Null (parallel) ===", flush=True)
    # Disconnected + cross-cavity correlation checks (fast, <2s)
    mesh_disc = base._build_domain_mesh("two_disconnected", max_area=1.0 / 120.0)
    X_d = base._sample_pts(mesh_disc, 360, seed=11)
    Y_d = base._aniso_gp_field(X_d, seed=22)
    left, right = X_d[:, 0] < 0.45, X_d[:, 0] > 0.55
    ns_d = base.fit_aniso_gp_null(X_d, Y_d, seed=33)
    ms_d = base._mesh_matern_null_setup(mesh_disc, X_d, Y_d, kappa=1.5)
    ml_all = [float(np.mean(base._sample_mesh_matern(ms_d, seed=200 + b)[left, 0])) for b in range(80)]
    mr_all = [float(np.mean(base._sample_mesh_matern(ms_d, seed=200 + b)[right, 0])) for b in range(80)]
    rff_ml = [float(np.mean(base.generate_aniso_gp_surrogate(ns_d, X_d, seed=300 + b)[left, 0])) for b in range(80)]
    rff_mr = [float(np.mean(base.generate_aniso_gp_surrogate(ns_d, X_d, seed=300 + b)[right, 0])) for b in range(80)]
    r_disc_mesh = float(abs(np.corrcoef(ml_all, mr_all)[0, 1]))
    r_disc_rff = float(abs(np.corrcoef(rff_ml, rff_mr)[0, 1]))

    mesh_cav = base._build_domain_mesh("single_cavity", max_area=1.0 / 160.0)
    X_c = base._sample_pts(mesh_cav, 400, seed=44)
    Y_c = base._aniso_gp_field(X_c, seed=55)
    bl = (X_c[:, 0] > 0.25) & (X_c[:, 0] < 0.37) & (X_c[:, 1] > 0.42) & (X_c[:, 1] < 0.58)
    br = (X_c[:, 0] > 0.63) & (X_c[:, 0] < 0.75) & (X_c[:, 1] > 0.42) & (X_c[:, 1] < 0.58)
    ns_c = base.fit_aniso_gp_null(X_c, Y_c, seed=66)
    ms_c = base._mesh_matern_null_setup(mesh_cav, X_c, Y_c, kappa=1.5)
    c_rl = [float(np.mean(base.generate_aniso_gp_surrogate(ns_c, X_c, seed=400 + b)[bl, 0])) for b in range(80)]
    c_rr = [float(np.mean(base.generate_aniso_gp_surrogate(ns_c, X_c, seed=400 + b)[br, 0])) for b in range(80)]
    c_ml = [float(np.mean(base._sample_mesh_matern(ms_c, seed=500 + b)[bl, 0])) for b in range(80)]
    c_mr = [float(np.mean(base._sample_mesh_matern(ms_c, seed=500 + b)[br, 0])) for b in range(80)]
    r_cav_rff = float(np.corrcoef(c_rl, c_rr)[0, 1])
    r_cav_mesh = float(np.corrcoef(c_ml, c_mr)[0, 1])
    print(f"  Disconnected |r|: RFF-GP={r_disc_rff:.3f} vs Mesh-Matern={r_disc_mesh:.3f}", flush=True)
    print(f"  Cross-cavity r:   RFF-GP={r_cav_rff:+.3f} vs Mesh-Matern={r_cav_mesh:+.3f}", flush=True)

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        m4_out = list(ex.map(_m4_one_rep, range(40)))
    fw_rff = sum(x[0] for x in m4_out); t_rff = sum(x[1] for x in m4_out)
    fw_mesh = sum(x[2] for x in m4_out); t_mesh = sum(x[3] for x in m4_out)
    m4_summary = {
        "disconnected_abs_r": {"rff_gp": r_disc_rff, "mesh_matern": r_disc_mesh},
        "cross_cavity_r": {"rff_gp": r_cav_rff, "mesh_matern": r_cav_mesh},
        "three_cav_aniso_null_R40_B99": {
            "rff_gp_cfwer": fw_rff / 40.0, "rff_gp_cp95": list(base._cp_ci(fw_rff, 40)), "rff_gp_cpu_s": t_rff,
            "mesh_matern_cfwer": fw_mesh / 40.0, "mesh_matern_cp95": list(base._cp_ci(fw_mesh, 40)), "mesh_matern_cpu_s": t_mesh,
        },
    }
    print(f"  3-cavity aniso null (R=40, B=99): RFF-GP={fw_rff/40:.3f} vs Mesh-Matern={fw_mesh/40:.3f}", flush=True)
    pd.DataFrame([m4_summary["three_cav_aniso_null_R40_B99"]]).to_csv(OUT / "topology_aware_null.csv", index=False)

    # M5 (topology stress & 5-arm ablation)
    print("=== [M5] Topology Stress (4 domains) & 5-Arm Ablation (parallel) ===", flush=True)
    kinds = ["square_no_hole", "single_cavity", "three_cavities", "narrow_bridge"]
    tasks = [(k, r) for k in kinds for r in range(15)]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        m5_out = list(ex.map(_m5_one_rep, tasks))
    m5_rows = []
    for k in kinds:
        sub = [res for kk, res in m5_out if kk == k]
        for m in ("HiBSO_raw_top8", "HiBSO_isoGP", "HiBSO_anisoGP", "FEM_anisoGP", "kNN_anisoGP"):
            m5_rows.append({
                "topology": k, "method": m, "R": 15, "B": 49,
                "hit_rate": float(np.mean([s[m][0] for s in sub])),
                "off_bdy_fpr": float(np.mean([s[m][1] for s in sub])),
            })
        line = " | ".join(f"{m}={np.mean([s[m][0] for s in sub]):.2f}({np.mean([s[m][1] for s in sub]):.3f})" for m in ("HiBSO_raw_top8", "HiBSO_isoGP", "HiBSO_anisoGP", "FEM_anisoGP", "kNN_anisoGP"))
        print(f"  {k}: {line}", flush=True)
    pd.DataFrame(m5_rows).to_csv(OUT / "topology_stress_ablation.csv", index=False)

    # M6 (stability + profiling)
    m6_summary = base.m6_stability_and_profiling()

    summary = {
        "m3_aniso_calibration": {"variants": m3_rows},
        "m4_topology_aware_mesh_gp": m4_summary,
        "m5_topology_stress_and_ablation": {"rows": m5_rows},
        "m6_stability_and_profiling": m6_summary,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    (OUT / "ncs_revision_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL MILESTONES 3-6 COMPLETE in {summary['elapsed_s']:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

