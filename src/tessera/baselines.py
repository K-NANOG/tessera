"""Perturbation-blind baselines -- the metric's artifact test.

A predictor that ignores the perturbation produces a level-independent response, so its CES
must be ~0. If such a baseline scored a positive CES, the metric would be rewarding something
other than the causal signal. These mirror the benchmark's model-free baselines (global mean,
cell-type mean); their defining property is level-independence.

The graph-coupled baseline (k-hop neighborhood mean) needs the spatial graph and arrives with
the real-data stage; its CES is 0 for the same reason.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class GlobalMeanBaseline:
    """Predicts the global mean regardless of perturbation -> normalized response == 1 -> CES 0."""

    def __init__(self, n_cells: int = 200) -> None:
        self.n_cells = int(n_cells)

    def predict_normalized_response(
        self,
        perturbed_genes: list[str],
        measured_genes: list[str],
        levels: np.ndarray,
    ) -> np.ndarray:
        levels = np.asarray(levels, dtype=float).ravel()
        return np.ones((self.n_cells, levels.size), dtype=float)


class CelltypeMeanBaseline:
    """Predicts a per-cell-type mean, still perturbation-blind -> CES 0.

    Accepts cell-type labels to mirror the benchmark's cell-type baseline signature; because the
    prediction does not depend on the perturbation level, the normalized response is 1 per cell.
    """

    def __init__(self, celltypes: Sequence[str]) -> None:
        self.celltypes = list(celltypes)
        self.n_cells = len(self.celltypes)

    def predict_normalized_response(
        self,
        perturbed_genes: list[str],
        measured_genes: list[str],
        levels: np.ndarray,
    ) -> np.ndarray:
        levels = np.asarray(levels, dtype=float).ravel()
        return np.ones((self.n_cells, levels.size), dtype=float)
