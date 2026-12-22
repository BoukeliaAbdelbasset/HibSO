#!/usr/bin/env python3
"""Fast (<60 s) end-to-end smoke test verifying HiBSO core operators:
  1. Hole-preserving triangulation on a synthetic three-cavity irregular domain.
  2. Broken Bernstein-Bezier spline fit (strictly convex Charbonnier IRLS).
  3. Anisotropic gradient-tensor RFF-GP null fitting & surrogate generation.
  4. Uniform random-tie-break pooled Blom normal scores & cluster FWER inference.
"""
from __future__ import annotations

import time
import numpy as np
from shapely.geometry import Polygon

from hibso.gcie import run_cluster_permutation_inference, standardize_obs_and_loo
from hibso.geometry.polygon import Domain
from hibso.geometry.triangulation import triangulate_domain
from hibso.models.hibso_l1 import HiBSOL1Config, HiBSOL1Model
from hibso.null_models.anisotropic_gp import fit_aniso_gp_null, generate_aniso_gp_surrogate


def main() -> int:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)

    # 1. Irregular domain with three internal cavities
    ext = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    h1 = [(0.20, 0.20), (0.33, 0.20), (0.33, 0.34), (0.20, 0.34)]
    h2 = [(0.62, 0.18), (0.76, 0.18), (0.76, 0.31), (0.62, 0.31)]
    h3 = [(0.38, 0.62), (0.54, 0.62), (0.54, 0.76), (0.38, 0.76)]
    mesh = triangulate_domain(Domain([Polygon(ext, [h1, h2, h3])]), max_area=1.0 / 160.0, min_angle=25.0)

    pts = []
    tot = 0
    while tot < 350:
        cand = rng.uniform(0.01, 0.99, size=(1200, 2))
        cand = cand[mesh.domain.contains(cand)]
        pts.append(cand)
        tot += len(cand)
    coords = np.vstack(pts)[:350].astype(np.float64)

    # Smooth null field (2 channels)
    y = np.column_stack([
        np.sin(2.0 * np.pi * coords[:, 0]) * np.cos(1.5 * np.pi * coords[:, 1]) + rng.normal(0, 0.05, len(coords)),
        np.cos(1.8 * np.pi * coords[:, 0]) + 0.5 * coords[:, 1] + rng.normal(0, 0.05, len(coords)),
    ])

    # 2. Strictly convex HiBSO-L1 fit
    cfg = HiBSOL1Config(degree=1, lam_grad=1e-3, lam_bend=0.0, alpha0=1e-2, alpha1=0.0, ridge=1e-6, max_iter=20)
    model = HiBSOL1Model(mesh, cfg)
    fit_obs = model.fit(coords, y)
    J_obs = fit_obs.J0
    assert np.all(np.isfinite(J_obs)), "Non-finite observed edge jumps"

    # 3. Anisotropic RFF-GP null surrogates (small B=19 for fast smoke test)
    null_state = fit_aniso_gp_null(coords, y)
    B = 19
    J_null = np.zeros((B, len(J_obs)), dtype=np.float64)
    for b in range(B):
        y_surr = generate_aniso_gp_surrogate(null_state, coords, seed=100 + b)
        assert y_surr.shape == y.shape and np.all(np.isfinite(y_surr)), "Invalid surrogate field"
        fit_b = model.fit(
            coords, y_surr, alpha0_edge=fit_obs.alpha0_eff, alpha1_edge=fit_obs.alpha1_eff
        )
        J_null[b] = fit_b.J0

    # 4. Uniform random-tie-break pooled normal scores & cluster FWER
    z_obs, z_null = standardize_obs_and_loo(J_obs, J_null, mode="normal_scores", seed=7)
    assert np.all(np.isfinite(z_obs)) and np.all(np.isfinite(z_null)), "Non-finite normal scores"
    res = run_cluster_permutation_inference(mesh, z_obs, z_null, tau_z=2.0)
    assert res is not None, "Cluster inference returned None"

    dt = time.perf_counter() - t0
    print(f"[SMOKE PASS] M={mesh.n_tris} tris, E={len(J_obs)} int edges, "
          f"mean_Z={float(np.mean(z_obs)):+.3f}, B={B}, elapsed={dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
