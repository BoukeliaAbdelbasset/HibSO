"""HiBSO spline model package (V7 IRLS + V8 Single-Factorization Cached ADMM)."""
from .hibso_admm import ADMMTiming, CachedADMMBatchSolver, fit_hibso_admm_batch
from .hibso_l1 import HiBSOL1Config, HiBSOL1Fit, HiBSOL1Model

__all__ = [
    "HiBSOL1Config",
    "HiBSOL1Fit",
    "HiBSOL1Model",
    "ADMMTiming",
    "CachedADMMBatchSolver",
    "fit_hibso_admm_batch",
]

