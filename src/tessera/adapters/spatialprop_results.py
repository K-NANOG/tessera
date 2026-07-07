"""Route A: score SpatialProp's own ``run_go_causal_eval`` output with tessera.

``run_go_causal_eval.py`` writes, per interaction, a ``{savename}_results.csv`` with columns
``Prop`` / ``Normalized Forward`` / ``Normalized Reverse`` / ``Celltype`` — the raw per-(cell×level)
normalized responses, *before* any CES contrast (the paper computes the contrast downstream and
ships none of it as reusable code). This module reads those CSVs and runs them through
``ces_from_arrays`` + the harness calibration, so tessera's scorer is validated directly against
the model author's *own* saved outputs — independent of our live adapter (Route B).
"""

from __future__ import annotations

import os
from collections.abc import Iterable

import numpy as np
import pandas as pd

from tessera.aggregate import benchmark_dataframe
from tessera.calibration import bh_fdr
from tessera.ces import CESResult, celltype_ces, ces_from_arrays

_FWD_COL = "Normalized Forward"
_REV_COL = "Normalized Reverse"
_PROP_COL = "Prop"
_CT_COL = "Celltype"


def read_results_csv(
    path: str | os.PathLike, with_celltype: bool = False
) -> tuple[np.ndarray, ...]:
    """Return ``(prop, fwd, rev)`` arrays from one ``*_results.csv``.

    With ``with_celltype=True`` the center cell's ``Celltype`` column is appended → a 4-tuple
    ``(prop, fwd, rev, celltype)``. If the column is absent (older outputs), every row is labelled
    ``"all"`` so downstream per-celltype scoring degrades to a single pooled group.
    """
    df = pd.read_csv(path)
    prop = df[_PROP_COL].to_numpy(dtype=float)
    fwd = df[_FWD_COL].to_numpy(dtype=float)
    rev = df[_REV_COL].to_numpy(dtype=float)
    if not with_celltype:
        return prop, fwd, rev
    if _CT_COL in df.columns:
        ct = df[_CT_COL].to_numpy(dtype=object)
    else:
        ct = np.array(["all"] * len(df), dtype=object)
    return prop, fwd, rev, ct


def _term_dirs(results_root: str | os.PathLike) -> list[str]:
    return sorted(
        d for d in os.listdir(results_root)
        if os.path.isdir(os.path.join(results_root, d))
    )


def score_results_dir(
    results_root: str | os.PathLike,
    savename: str,
    terms: Iterable[str] | None = None,
    calibrate: bool = True,
    n_perm: int = 499,
    conf: float = 0.95,
    seed: int = 0,
    by_celltype: bool = False,
    min_cells: int = 50,
) -> pd.DataFrame:
    """Score every ``<term>/<savename>_results.csv`` under ``results_root``.

    ``results_root`` is SpatialProp's ``results/go_causal_interaction_final/<exp>/<model_type>``
    directory (one subdir per scored interaction). ``savename`` is its
    ``<perturb_approach>_<num_props>steps_<model_type>`` stem, e.g. ``multiplier_10steps_model``.
    Returns the same one-row-per-interaction frame as the live benchmark.

    With ``by_celltype=True`` the score is resolved by the center cell's ``Celltype`` column
    (Route A's receiver-celltype axis) — one row per (term, celltype), cell types below
    ``min_cells`` flagged under-powered, BH-FDR computed across all (term, celltype) cells. The
    default pooled path is unchanged.
    """
    term_list = list(terms) if terms is not None else _term_dirs(results_root)
    results: list[CESResult] = []
    for term in term_list:
        csv = os.path.join(results_root, term, f"{savename}_results.csv")
        if not os.path.exists(csv):
            continue
        if by_celltype:
            prop, fwd, rev, ct = read_results_csv(csv, with_celltype=True)
            results.extend(
                celltype_ces(
                    prop, fwd, rev, ct,
                    term=term, min_cells=min_cells,
                    calibrate=calibrate, n_perm=n_perm, conf=conf, seed=seed,
                )
            )
        else:
            prop, fwd, rev = read_results_csv(csv)
            res = ces_from_arrays(prop, fwd, rev, term=term)
            if calibrate:
                res.calibrate(conf=conf, n_perm=n_perm, seed=seed)
            results.append(res)

    if calibrate and results:
        pvals = np.array([r.pvalue if r.pvalue is not None else np.nan for r in results])
        qvals = bh_fdr(pvals)
        for r, q in zip(results, qvals, strict=True):
            r.qvalue = float(q) if np.isfinite(q) else None

    return benchmark_dataframe(results)
