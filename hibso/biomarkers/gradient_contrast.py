"""Normal-gradient contrast  G_perp(e) = n_e . (grad f_{T+}(m_e) - grad f_{T-}(m_e)).

Units: [field units] / [length] in the *normalised* slide coordinates (sqrt(domain area) = 1); apply the
inverse scale of ``Similarity`` to recover physical units. Sign convention: ``n_e`` points out of T+ into T-
(see :class:`hibso.geometry.triangulation.Mesh`). This is a *descriptive contrast*, not a physical flux.
Invariant under rigid motions (scalar), whereas the individual one-sided gradients are vectors (equivariant).
"""
from __future__ import annotations

import numpy as np

from ..splines.derivatives import evaluate_gradient


def normal_gradient_contrast(mesh, C: np.ndarray, d: int) -> np.ndarray:
    """(E_int, G) normal-gradient contrast at interior-edge midpoints."""
    C = C.reshape(C.shape[0], -1)
    ie = mesh.interior
    mid = mesh.midpoints[ie]
    gp = evaluate_gradient(mesh, C, mid, d, tri_idx=mesh.edge_tris[ie, 0])
    gm = evaluate_gradient(mesh, C, mid, d, tri_idx=mesh.edge_tris[ie, 1])
    return np.einsum("ec,ecg->eg", mesh.normals[ie], gp - gm)
