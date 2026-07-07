"""Gene-set response primitives.

The normalized response of a gene set in a cell is the ratio of its expression sum after
perturbation to its sum before perturbation. ``gene_set_sum`` defaults to the **raw** sum,
matching the benchmark's *scoring path* (``scripts/run_go_causal_eval.py``, plain
``torch.sum``), which is what produces the published mean CES ≈ 0.094. The repo's
``metric_utils.get_gene_set_sum_of_log1p`` (sum of ``log1p(expr)``) is a *plotting-only*
helper and does NOT feed CES; pass ``log1p=True`` only to reproduce those plots.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _gene_indices(var_names: Sequence[str], gene_set: Sequence[str]) -> np.ndarray:
    """Indices of ``gene_set`` within ``var_names`` (case-insensitive, first occurrence)."""
    lookup: dict[str, int] = {}
    for i, name in enumerate(var_names):
        key = str(name).upper()
        if key not in lookup:
            lookup[key] = i
    idx = [lookup[g.upper()] for g in gene_set if g.upper() in lookup]
    return np.asarray(idx, dtype=int)


def gene_set_sum(
    expr: np.ndarray,
    var_names: Sequence[str],
    gene_set: Sequence[str],
    log1p: bool = False,
) -> np.ndarray:
    """Per-cell sum of expression over the genes in ``gene_set`` present in the data.

    Parameters
    ----------
    expr : ndarray, shape (n_cells, n_genes)
    var_names : sequence of gene symbols labelling the columns of ``expr``
    gene_set : gene symbols to sum over (matched case-insensitively)
    log1p : if False (default), sum raw expression — matching the benchmark's scoring
        path (``run_go_causal_eval.py``) and the published CES ≈ 0.094. Set True only to
        reproduce the ``get_gene_set_sum_of_log1p`` plotting helper (not used for CES).

    Returns
    -------
    ndarray, shape (n_cells,). Cells contribute 0 when no gene in the set is present.
    """
    expr = np.asarray(expr, dtype=float)
    idx = _gene_indices(var_names, gene_set)
    if idx.size == 0:
        return np.zeros(expr.shape[0], dtype=float)
    sub = expr[:, idx]
    if log1p:
        sub = np.log1p(sub)
    return sub.sum(axis=1)


def normalized_response(perturbed_sum: np.ndarray, unperturbed_sum: np.ndarray) -> np.ndarray:
    """Normalized response ``Σ(perturbed) / Σ(unperturbed)`` per cell.

    Cells with a zero unperturbed sum are undefined and returned as NaN (callers gate on
    finiteness; the benchmark includes only cells with nonzero starting sums for both sets).
    """
    perturbed_sum = np.asarray(perturbed_sum, dtype=float)
    unperturbed_sum = np.asarray(unperturbed_sum, dtype=float)
    out = np.full(perturbed_sum.shape, np.nan, dtype=float)
    nz = unperturbed_sum != 0
    out[nz] = perturbed_sum[nz] / unperturbed_sum[nz]
    return out
