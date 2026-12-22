"""Convergence bookkeeping and failure diagnostics for the alternating solver."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class History:
    objective: list = field(default_factory=list)
    data: list = field(default_factory=list)
    linear_residual: list = field(default_factory=list)
    gate_kkt: list = field(default_factory=list)
    gate_violation: list = field(default_factory=list)
    coef_seconds: list = field(default_factory=list)
    gate_seconds: list = field(default_factory=list)
    max_dgamma: list = field(default_factory=list)
    solver_iters: list = field(default_factory=list)

    def as_dict(self):
        return {k: list(map(float, v)) for k, v in self.__dict__.items()}


@dataclass
class Diagnostics:
    status: str = "unknown"  # converged | max_iter | failed
    messages: list = field(default_factory=list)
    n_outer: int = 0
    monotone: bool = True
    max_increase: float = 0.0
    wall_seconds: float = 0.0
    peak_memory_mb: float = float("nan")

    def fail(self, msg):
        self.status = "failed"
        self.messages.append(msg)


def check_monotone(obj: list, rtol: float = 1e-9):
    """Return (monotone, max relative increase) for an objective trace."""
    o = np.asarray(obj)
    if len(o) < 2:
        return True, 0.0
    inc = np.diff(o) / np.maximum(np.abs(o[:-1]), 1e-300)
    m = float(inc.max())
    return bool(m <= rtol), max(m, 0.0)
