"""Perturbation primitives, matching the SpatialProp / CausalInteractionBench convention.

Perturbation is **multiplicative** over a **geometric** level grid: the sender gene set's
expression is multiplied by a factor sweeping ``10**linspace(0, 1, N)`` in [1, 10].
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def perturbation_grid(n: int = 10, low: float = 0.0, high: float = 1.0) -> np.ndarray:
    """Geometric multiplier grid ``10**linspace(low, high, n)``.

    Defaults give ``n`` levels in [1, 10], matching the benchmark (``props = 10**linspace(0,1,N)``).
    """
    if n < 2:
        raise ValueError("need at least 2 perturbation levels to estimate a correlation")
    return np.power(10.0, np.linspace(low, high, n))


def perturb_multiplicative(
    expr: np.ndarray,
    gene_idx: Sequence[int] | np.ndarray,
    level: float,
) -> np.ndarray:
    """Return a copy of ``expr`` (cells x genes) with ``gene_idx`` columns multiplied by ``level``.

    This is the ``method="multiply"`` perturbation: it scales the targeted genes' expression
    in place of the original values (it does not add).
    """
    out = np.array(expr, dtype=float, copy=True)
    idx = np.asarray(gene_idx, dtype=int)
    if idx.size:
        out[:, idx] *= float(level)
    return out
