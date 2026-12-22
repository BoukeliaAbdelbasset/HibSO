"""Sparse symmetric positive definite solves for the spline coefficients.

The coefficient normal-equation matrix is

    A = s_d B^T B + lam E + H0^T D0 H0 + H1^T D1 H1 + eps I,

a sum of positive semi-definite terms plus ``eps I`` (eps > 0), hence symmetric positive definite
*by construction of the ridge term*; without the ridge it is only positive semidefinite (null space:
elements without data whose Hessian-free (affine) part is not pinned by the jump terms). The ridge
shrinks toward a user-supplied prior mean, which is the explicit null-space handling.

Backends: ``direct`` (SuperLU in symmetric mode - scipy has no sparse Cholesky; CHOLMOD via scikit-sparse is
used automatically if importable) and ``cg`` (Jacobi- or ILU-preconditioned conjugate gradients).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class SolveInfo:
    method: str
    seconds: float
    iterations: int
    rel_residual: float
    converged: bool
    cond_estimate: float | None = None


class SPDFactor:
    """Factorisation of an SPD sparse matrix reusable for many right-hand sides."""

    def __init__(self, A: sp.spmatrix, method: str = "direct", cg_tol: float = 1e-10, cg_maxiter: int = 5000):
        self.A = A.tocsc()
        self.method = method
        self.cg_tol, self.cg_maxiter = cg_tol, cg_maxiter
        t0 = time.perf_counter()
        self._chol = None
        if method == "direct":
            try:
                from sksparse.cholmod import cholesky  # type: ignore

                self._chol = cholesky(self.A)
                self.backend = "cholmod"
            except Exception:
                self._lu = spla.splu(self.A, permc_spec="MMD_ATA", diag_pivot_thresh=0.0,
                                     options=dict(SymmetricMode=True))
                self.backend = "superlu-symmetric-mmd-ata"
        elif method == "cg":
            d = self.A.diagonal()
            if np.any(d <= 0):
                raise np.linalg.LinAlgError("non-positive diagonal; matrix not SPD")
            try:
                ilu = spla.spilu(self.A, drop_tol=1e-5, fill_factor=20)
                # Verify ILU operator is stable and SPD-friendly; fall back to Jacobi otherwise
                probe = ilu.solve(np.ones(self.A.shape[0]))
                if not np.all(np.isfinite(probe)) or np.dot(np.ones(self.A.shape[0]), probe) <= 0:
                    raise RuntimeError("unstable ILU preconditioner")
                self._M = spla.LinearOperator(self.A.shape, ilu.solve)
                self.backend = "cg+ilu"
            except Exception:
                self._M = sp.diags(1.0 / d)
                self.backend = "cg+jacobi"
        else:
            raise ValueError(method)
        self.factor_seconds = time.perf_counter() - t0

    def solve_fast(self, rhs: np.ndarray) -> np.ndarray:
        """Solve A X = rhs using cached factorization without diagnostic residual matmul."""
        r = np.atleast_2d(rhs.T).T if rhs.ndim == 1 else rhs
        if self.method == "direct":
            if self._chol is not None:
                X = np.asarray(self._chol(r))
            else:
                X = self._lu.solve(np.asfortranarray(r, dtype=np.float64))
            return X[:, 0] if rhs.ndim == 1 else X
        X, _ = self.solve(rhs)
        return X

    def solve(self, rhs: np.ndarray):
        t0 = time.perf_counter()
        r = np.atleast_2d(rhs.T).T if rhs.ndim == 1 else rhs
        X = np.zeros_like(r, dtype=float)
        its = 0
        if self.method == "direct":
            if self._chol is not None:
                X = np.asarray(self._chol(r))
            else:
                X = self._lu.solve(np.asarray(r, float))
        else:
            for g in range(r.shape[1]):
                cnt = [0]

                def cb(_):
                    cnt[0] += 1

                if self.backend == "cg+ilu":
                    # ILU is not guaranteed symmetric; use GMRES for robust preconditioned solve
                    x, info = spla.gmres(self.A, r[:, g], rtol=self.cg_tol, maxiter=min(self.cg_maxiter, 500),
                                         restart=50, M=self._M, callback=cb, callback_type="legacy")
                else:
                    x, info = spla.cg(self.A, r[:, g], rtol=self.cg_tol, maxiter=self.cg_maxiter, M=self._M, callback=cb)
                X[:, g] = x
                its = max(its, cnt[0])
        res = np.linalg.norm(self.A @ X - r) / max(np.linalg.norm(r), 1e-300)
        info = SolveInfo(self.backend, time.perf_counter() - t0, its, float(res), bool(res < 1e-6))
        return (X[:, 0] if rhs.ndim == 1 else X), info


def solve_spd(A, rhs, method="direct", **kw):
    f = SPDFactor(A, method, **kw)
    return f.solve(rhs)


def estimate_condition(A: sp.spmatrix, k: int = 1) -> float:
    """Rough 2-norm condition estimate via extremal eigenvalues (Lanczos); for diagnostics only."""
    try:
        lmax = spla.eigsh(A, k=1, which="LA", return_eigenvectors=False, tol=1e-3)[0]
        lmin = spla.eigsh(A, k=1, sigma=0, which="LM", return_eigenvectors=False, tol=1e-3)[0]
        return float(lmax / lmin)
    except Exception:
        return float("nan")
