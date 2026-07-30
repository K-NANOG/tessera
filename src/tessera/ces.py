"""The Causality Enrichment Score harness.

CES = rho_forward - rho_reverse, where each rho is the Spearman correlation between the
perturbation level and the normalized response of the masked center cell:

- forward  : perturb the *sender* (production) set, measure the *receiver* (response) set
- reverse  : perturb the receiver, measure the sender (should be flat)

Any model plugs in through one method, ``predict_normalized_response(perturbed_genes,
measured_genes, levels) -> ndarray of shape (n_cells, n_levels)``. The harness handles the
forward/reverse contrast, the validity gate, calibration, and aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from tessera.calibration import (
    ClusterCI,
    CrossedCI,
    DifferenceCI,
    MixedCI,
    cluster_ces_inference,
    crossed_ces_inference,
    mixed_ces_inference,
    permutation_pvalue_ces,
    spearman,
    zou2007_difference_ci,
)
from tessera.perturb import perturbation_grid


@runtime_checkable
class PerturbationModel(Protocol):
    """A model that predicts normalized responses under a multiplicative perturbation."""

    def predict_normalized_response(
        self,
        perturbed_genes: list[str],
        measured_genes: list[str],
        levels: np.ndarray,
    ) -> np.ndarray:
        """Return normalized responses of shape ``(n_cells, len(levels))``.

        Each entry is ``Σ(measured set, perturbed) / Σ(measured set, unperturbed)`` for one
        center cell at one perturbation level. Non-finite entries mark invalid cells.
        """
        ...


@dataclass
class CESResult:
    """CES and its calibration for a single interaction."""

    ces: float
    rho_forward: float
    rho_reverse: float
    corr_fwd_rev: float
    n_points: int
    n_cells: int
    term: str | None = None
    celltype: str | None = None
    ci: DifferenceCI | None = None
    pvalue: float | None = None
    qvalue: float | None = None
    cluster_ci: ClusterCI | None = None  # spatially-valid (cluster-robust) inference
    cluster_qvalue: float | None = None  # BH-FDR over the cluster-robust p-values
    mixed_ci: MixedCI | None = None      # mixed-effects (NEBULA-class) inference, convergent check
    mixed_qvalue: float | None = None    # BH-FDR over the mixed-effects p-values
    crossed_ci: CrossedCI | None = None  # two crossed factors (animal x region), neither nested
    crossed_qvalue: float | None = None  # BH-FDR over the crossed p-values
    # gated, flattened analysis arrays (retained so calibration can reuse them)
    prop: np.ndarray | None = field(default=None, repr=False)
    fwd: np.ndarray | None = field(default=None, repr=False)
    rev: np.ndarray | None = field(default=None, repr=False)

    @property
    def passes_positive_forward(self) -> bool:
        """Whether this interaction survives the positive-forward-correlation filter."""
        return self.rho_forward > 0

    def calibrate(
        self,
        conf: float = 0.95,
        n_perm: int = 999,
        var_factor: float = 1.0,
        seed: int = 0,
    ) -> CESResult:
        """Attach the Zou-2007 CI and a permutation p-value (in place)."""
        if self.n_points > 3 and self.prop is not None:
            self.ci = zou2007_difference_ci(
                self.rho_forward,
                self.rho_reverse,
                self.corr_fwd_rev,
                self.n_points,
                conf=conf,
                var_factor=var_factor,
            )
            self.pvalue = permutation_pvalue_ces(
                self.prop, self.fwd, self.rev, n_perm=n_perm, seed=seed
            )
        return self


def compute_ces(prop: np.ndarray, fwd: np.ndarray, rev: np.ndarray) -> float:
    """Core contrast ``spearman(prop, fwd) - spearman(prop, rev)`` (model-free)."""
    return spearman(prop, fwd) - spearman(prop, rev)


def ces_from_arrays(
    prop: np.ndarray,
    fwd: np.ndarray,
    rev: np.ndarray,
    n_cells: int | None = None,
    term: str | None = None,
) -> CESResult:
    """Build a :class:`CESResult` from already-flattened (level, fwd, rev) rows.

    Each input is one entry per (center cell × perturbation level): ``prop`` the perturbation
    level, ``fwd``/``rev`` the normalized forward/reverse responses. This scores arrays produced
    *elsewhere*, e.g. SpatialProp's own ``run_go_causal_eval`` ``*_results.csv`` (Route A), with
    the exact same contrast and calibration the live harness uses, so tessera's scorer can be
    checked against the model author's saved outputs. Non-finite rows are dropped.
    """
    prop = np.asarray(prop, dtype=float).ravel()
    fwd = np.asarray(fwd, dtype=float).ravel()
    rev = np.asarray(rev, dtype=float).ravel()
    valid = np.isfinite(prop) & np.isfinite(fwd) & np.isfinite(rev)
    prop, fwd, rev = prop[valid], fwd[valid], rev[valid]
    if prop.size == 0:
        return CESResult(0.0, 0.0, 0.0, 0.0, 0, 0, term=term,
                         prop=np.empty(0), fwd=np.empty(0), rev=np.empty(0))
    rho_f = spearman(prop, fwd)
    rho_r = spearman(prop, rev)
    r_kh = spearman(fwd, rev)
    if n_cells is None:
        n_levels = np.unique(prop).size
        n_cells = int(prop.size // n_levels) if n_levels else 0
    return CESResult(
        ces=rho_f - rho_r,
        rho_forward=rho_f,
        rho_reverse=rho_r,
        corr_fwd_rev=r_kh,
        n_points=int(prop.size),
        n_cells=int(n_cells),
        term=term,
        prop=prop,
        fwd=fwd,
        rev=rev,
    )


def ces_from_arrays_clustered(
    prop: np.ndarray,
    fwd: np.ndarray,
    rev: np.ndarray,
    cluster: np.ndarray,
    cell: np.ndarray | None = None,
    term: str | None = None,
    conf: float = 0.95,
    min_cells_per_cluster: int = 10,
    alternative: str = "greater",
    cluster_b: np.ndarray | None = None,
) -> CESResult:
    """Score one interaction and attach **spatially-valid** (cluster-robust) inference.

    Builds the pooled :class:`CESResult` (the same point estimate as :func:`ces_from_arrays`) and
    additionally attaches a :class:`~tessera.calibration.ClusterCI` computed by treating the
    per-row ``cluster`` label (e.g. each cell's source animal) as the independent unit. The pooled
    ``ces``/``ci``/``pvalue`` remain the naive (cell-as-unit) numbers, so a caller can report the
    naive and the cluster-robust interval side by side; ``cluster_ci`` is the honest one when cells
    are spatially autocorrelated.

    When a per-row ``cell`` label is supplied, a :class:`~tessera.calibration.MixedCI` (the
    NEBULA-class mixed-effects estimator: per-cell CES with a cluster random intercept) is attached
    as ``mixed_ci``, an independent, convergent cross-check on the same pseudoreplication fix.

    ``cluster_b`` supplies a *second* grouping that crosses the first (the animal beside the region,
    recovered by :func:`tessera.labels_from_obs`), and attaches a
    :class:`~tessera.calibration.CrossedCI` as ``crossed_ci``. Reach for it when
    :func:`tessera.crossing_table` shows the design is crossed, since clustering on either factor
    alone then leaves the other's variance in the residual. The crossed estimator models the
    per-cell CES, so it requires ``cell``.
    """
    res = ces_from_arrays(prop, fwd, rev, term=term)
    res.cluster_ci = cluster_ces_inference(
        prop, fwd, rev, cluster,
        conf=conf, min_cells_per_cluster=min_cells_per_cluster, alternative=alternative,
    )
    if cell is not None:
        res.mixed_ci = mixed_ces_inference(
            prop, fwd, rev, cluster, cell, conf=conf, alternative=alternative,
        )
    if cluster_b is not None:
        if cell is None:
            raise ValueError(
                "cluster_b needs a per-row `cell` label: the crossed estimator models the per-cell "
                "CES, so without it the second factor would be silently ignored"
            )
        res.crossed_ci = crossed_ces_inference(
            prop, fwd, rev, cluster, cluster_b, cell, conf=conf, alternative=alternative,
            # Same floor the one-way arm uses, so the two are scored over the same level set.
            # Without it the crossed model kept levels `cluster_ces_inference` had refused, and
            # the counts from the two arms were not level-for-level comparable.
            min_cells_per_level=min_cells_per_cluster,
        )
    return res


def _stable_unique(values: np.ndarray) -> list:
    """Unique entries in first-appearance order (stable across runs, unlike ``np.unique``)."""
    seen: dict = {}
    for v in values:
        if v not in seen:
            seen[v] = None
    return list(seen)


def celltype_ces(
    prop: np.ndarray,
    fwd: np.ndarray,
    rev: np.ndarray,
    celltype: np.ndarray,
    *,
    term: str | None = None,
    min_cells: int = 50,
    calibrate: bool = False,
    n_perm: int = 499,
    conf: float = 0.95,
    seed: int = 0,
) -> list[CESResult]:
    """Partition already-flattened (level, fwd, rev) rows by *receiver* cell type → per-type CES.

    Each input is one entry per (center cell × perturbation level); ``celltype`` is the center
    (receiver) cell's type for that row. For every cell type with at least ``min_cells`` center
    cells, the CES is the *same* ``spearman(prop, fwd) - spearman(prop, rev)`` contrast as
    :func:`ces_from_arrays`, computed within that type's rows. Types below the floor (his
    ``min_pairs = 50`` convention) are returned as **under-powered**, a ``CESResult`` with NaN
    ces and the real ``n_cells`` recorded, never silently dropped.

    The math is defined once: each above-floor group is scored by reusing ``ces_from_arrays``.
    A single-cell-type input therefore reduces exactly to the pooled ``ces_from_arrays`` result.
    Results are ordered by descending cell count so the best-powered types lead.
    """
    prop = np.asarray(prop, dtype=float).ravel()
    fwd = np.asarray(fwd, dtype=float).ravel()
    rev = np.asarray(rev, dtype=float).ravel()
    celltype = np.asarray(celltype, dtype=object).ravel()
    n = prop.size
    if not (fwd.size == rev.size == celltype.size == n):
        raise ValueError(
            f"length mismatch: prop={n}, fwd={fwd.size}, rev={rev.size}, celltype={celltype.size}"
        )

    groups: list[CESResult] = []
    for ct in _stable_unique(celltype):
        mask = celltype == ct
        gp, gf, gr = prop[mask], fwd[mask], rev[mask]
        finite = np.isfinite(gp) & np.isfinite(gf) & np.isfinite(gr)
        gpf = gp[finite]
        n_levels = int(np.unique(gpf).size) if gpf.size else 0
        n_cells = int(gpf.size // n_levels) if n_levels else 0
        if n_cells < min_cells:
            groups.append(
                CESResult(
                    ces=float("nan"),
                    rho_forward=float("nan"),
                    rho_reverse=float("nan"),
                    corr_fwd_rev=float("nan"),
                    n_points=int(gp.size),
                    n_cells=n_cells,
                    term=term,
                    celltype=str(ct),
                )
            )
            continue
        res = ces_from_arrays(gp, gf, gr, n_cells=n_cells, term=term)
        res.celltype = str(ct)
        if calibrate:
            res.calibrate(conf=conf, n_perm=n_perm, seed=seed)
        groups.append(res)

    groups.sort(key=lambda r: r.n_cells, reverse=True)
    return groups


def run_term(
    model: PerturbationModel,
    production: list[str],
    response: list[str],
    levels: np.ndarray,
    term: str | None = None,
) -> CESResult:
    """Score one interaction: build forward/reverse responses, compute CES, gate invalid cells."""
    levels = np.asarray(levels, dtype=float).ravel()
    fwd = np.asarray(model.predict_normalized_response(production, response, levels), dtype=float)
    rev = np.asarray(model.predict_normalized_response(response, production, levels), dtype=float)
    if fwd.shape != rev.shape:
        raise ValueError(f"forward/reverse response shapes differ: {fwd.shape} vs {rev.shape}")
    if fwd.ndim != 2 or fwd.shape[1] != levels.size:
        raise ValueError(
            f"model must return (n_cells, {levels.size}=n_levels); got shape {fwd.shape}"
        )

    # per-cell validity gate: keep cells finite at every level for BOTH directions
    valid = np.all(np.isfinite(fwd), axis=1) & np.all(np.isfinite(rev), axis=1)
    fwd, rev = fwd[valid], rev[valid]
    n_cells = int(fwd.shape[0])
    if n_cells == 0:
        return CESResult(
            0.0, 0.0, 0.0, 0.0, 0, 0, term=term, prop=np.empty(0), fwd=np.empty(0), rev=np.empty(0)
        )

    prop = np.broadcast_to(levels, fwd.shape).reshape(-1)
    fwd_f = fwd.reshape(-1)
    rev_f = rev.reshape(-1)
    rho_f = spearman(prop, fwd_f)
    rho_r = spearman(prop, rev_f)
    r_kh = spearman(fwd_f, rev_f)
    return CESResult(
        ces=rho_f - rho_r,
        rho_forward=rho_f,
        rho_reverse=rho_r,
        corr_fwd_rev=r_kh,
        n_points=int(prop.size),
        n_cells=n_cells,
        term=term,
        prop=prop,
        fwd=fwd_f,
        rev=rev_f,
    )


def run_benchmark(
    model: PerturbationModel,
    bench,
    levels: np.ndarray | None = None,
    n_levels: int = 10,
    terms: list[str] | None = None,
    calibrate: bool = True,
    n_perm: int = 499,
    conf: float = 0.95,
    seed: int = 0,
):
    """Score every interaction in ``bench`` and return a one-row-per-interaction DataFrame.

    With ``calibrate`` (default), each interaction gets a Zou-2007 CI and a permutation
    p-value, and BH-FDR q-values are computed across all scored interactions.
    """
    from tessera.aggregate import benchmark_dataframe  # local import avoids a cycle
    from tessera.calibration import bh_fdr

    if levels is None:
        levels = perturbation_grid(n_levels)
    term_list = terms if terms is not None else bench.terms

    results: list[CESResult] = []
    for t in term_list:
        production, response = bench.pairs(t)
        res = run_term(model, production, response, levels, term=t)
        if calibrate:
            res.calibrate(conf=conf, n_perm=n_perm, seed=seed)
        results.append(res)

    if calibrate:
        pvals = np.array([r.pvalue if r.pvalue is not None else np.nan for r in results])
        qvals = bh_fdr(pvals)
        for r, q in zip(results, qvals, strict=True):
            r.qvalue = float(q) if np.isfinite(q) else None

    return benchmark_dataframe(results)


def run_term_clustered(
    model: PerturbationModel,
    production: list[str],
    response: list[str],
    levels: np.ndarray,
    center_clusters: np.ndarray,
    term: str | None = None,
    min_cells_per_cluster: int = 10,
    calibrate_naive: bool = True,
    n_perm: int = 499,
    conf: float = 0.95,
    seed: int = 0,
    center_clusters_b: np.ndarray | None = None,
) -> CESResult:
    """Score one interaction with **spatially-valid** (cluster-robust) inference attached.

    Same forward/reverse construction and validity gate as :func:`run_term`, but each surviving
    cell's cluster label (e.g. its source animal, in ``center_clusters`` aligned to the model's row
    order) is broadcast across levels and the result carries a :class:`ClusterCI` treating the
    cluster as the independent unit. The pooled ``ces`` and (with ``calibrate_naive``) the naive
    cell-as-unit interval are kept alongside, so the inflation is visible.

    ``center_clusters_b`` supplies a second per-cell grouping that crosses the first, and attaches a
    :class:`CrossedCI` besides. Both label vectors are gated by the same validity mask, so the row
    order of the two factors cannot drift apart.
    """
    levels = np.asarray(levels, dtype=float).ravel()
    fwd = np.asarray(model.predict_normalized_response(production, response, levels), dtype=float)
    rev = np.asarray(model.predict_normalized_response(response, production, levels), dtype=float)
    if fwd.shape != rev.shape:
        raise ValueError(f"forward/reverse response shapes differ: {fwd.shape} vs {rev.shape}")
    if fwd.ndim != 2 or fwd.shape[1] != levels.size:
        raise ValueError(f"model must return (n_cells, {levels.size}=n_levels); got {fwd.shape}")
    cl = np.asarray(center_clusters, dtype=object).ravel()
    if cl.size != fwd.shape[0]:
        raise ValueError(f"center_clusters length {cl.size} != n_cells {fwd.shape[0]}")
    cl_b = None
    if center_clusters_b is not None:
        cl_b = np.asarray(center_clusters_b, dtype=object).ravel()
        if cl_b.size != fwd.shape[0]:
            raise ValueError(f"center_clusters_b length {cl_b.size} != n_cells {fwd.shape[0]}")

    valid = np.all(np.isfinite(fwd), axis=1) & np.all(np.isfinite(rev), axis=1)
    fwd, rev, cl = fwd[valid], rev[valid], cl[valid]
    if cl_b is not None:
        cl_b = cl_b[valid]
    if fwd.shape[0] == 0:
        return CESResult(0.0, 0.0, 0.0, 0.0, 0, 0, term=term,
                         prop=np.empty(0), fwd=np.empty(0), rev=np.empty(0))
    prop = np.broadcast_to(levels, fwd.shape).reshape(-1)
    fwd_f, rev_f = fwd.reshape(-1), rev.reshape(-1)
    cl_rows = np.repeat(cl, levels.size)
    cl_b_rows = np.repeat(cl_b, levels.size) if cl_b is not None else None
    cell_rows = np.repeat(np.arange(fwd.shape[0]), levels.size)  # cell id per (cell x level) row
    res = ces_from_arrays_clustered(
        prop, fwd_f, rev_f, cl_rows, cell=cell_rows, term=term, conf=conf,
        min_cells_per_cluster=min_cells_per_cluster, cluster_b=cl_b_rows,
    )
    if calibrate_naive:
        res.calibrate(conf=conf, n_perm=n_perm, seed=seed)
    return res


def run_benchmark_clustered(
    model: PerturbationModel,
    bench,
    center_clusters: np.ndarray,
    levels: np.ndarray | None = None,
    n_levels: int = 10,
    terms: list[str] | None = None,
    min_cells_per_cluster: int = 10,
    calibrate_naive: bool = True,
    n_perm: int = 499,
    conf: float = 0.95,
    seed: int = 0,
    center_clusters_b: np.ndarray | None = None,
):
    """Spatially-valid benchmark: one row per interaction with the cluster-robust CI/p attached.

    BH-FDR is computed across the **cluster-robust** p-values (the honest family), and separately
    across the naive p-values when ``calibrate_naive``. The output frame carries both so the
    inflation (naive-significant vs cluster-significant) is reportable side by side.

    Supplying ``center_clusters_b`` adds a second per-cell grouping that crosses the first (the
    animal beside the region), so every row also carries the crossed estimate with its own BH-FDR
    family across the same pre-specified interactions. Each family is adjusted on its own, since a
    q-value only means anything relative to the set of tests it was computed over.
    """
    from tessera.aggregate import benchmark_dataframe  # local import avoids a cycle
    from tessera.calibration import bh_fdr

    if levels is None:
        levels = perturbation_grid(n_levels)
    term_list = terms if terms is not None else bench.terms

    results: list[CESResult] = []
    for t in term_list:
        production, response = bench.pairs(t)
        results.append(run_term_clustered(
            model, production, response, levels, center_clusters,
            term=t, min_cells_per_cluster=min_cells_per_cluster,
            calibrate_naive=calibrate_naive, n_perm=n_perm, conf=conf, seed=seed,
            center_clusters_b=center_clusters_b,
        ))

    if results:
        cl_p = np.array([r.cluster_ci.pvalue if r.cluster_ci is not None else np.nan
                         for r in results])
        cl_q = bh_fdr(cl_p)
        for r, q in zip(results, cl_q, strict=True):
            r.cluster_qvalue = float(q) if np.isfinite(q) else None
        mx_p = np.array([r.mixed_ci.pvalue if r.mixed_ci is not None else np.nan
                         for r in results])
        if np.isfinite(mx_p).any():
            mx_q = bh_fdr(mx_p)
            for r, q in zip(results, mx_q, strict=True):
                r.mixed_qvalue = float(q) if np.isfinite(q) else None
        cx_p = np.array([r.crossed_ci.pvalue if r.crossed_ci is not None else np.nan
                         for r in results])
        if np.isfinite(cx_p).any():
            cx_q = bh_fdr(cx_p)
            for r, q in zip(results, cx_q, strict=True):
                r.crossed_qvalue = float(q) if np.isfinite(q) else None
        if calibrate_naive:
            n_q = bh_fdr(np.array([r.pvalue if r.pvalue is not None else np.nan for r in results]))
            for r, q in zip(results, n_q, strict=True):
                r.qvalue = float(q) if np.isfinite(q) else None

    return benchmark_dataframe(results)


def run_term_celltype(
    model: PerturbationModel,
    production: list[str],
    response: list[str],
    levels: np.ndarray,
    center_celltypes: np.ndarray,
    term: str | None = None,
    min_cells: int = 50,
    calibrate: bool = False,
    n_perm: int = 499,
    conf: float = 0.95,
    seed: int = 0,
) -> list[CESResult]:
    """Score one interaction resolved by *receiver* (center) cell type, no model re-run vs pooled.

    Builds the forward/reverse responses exactly as :func:`run_term` (same both-directions finite
    gate), then broadcasts each surviving cell's center cell type across the perturbation levels and
    partitions via :func:`celltype_ces`. ``center_celltypes`` is the per-cell receiver type aligned
    to the model's row order (length = n_cells *before* the gate). Returns one ``CESResult`` per
    receiver cell type for this term (empty if no cell survives the gate).
    """
    levels = np.asarray(levels, dtype=float).ravel()
    fwd = np.asarray(model.predict_normalized_response(production, response, levels), dtype=float)
    rev = np.asarray(model.predict_normalized_response(response, production, levels), dtype=float)
    if fwd.shape != rev.shape:
        raise ValueError(f"forward/reverse response shapes differ: {fwd.shape} vs {rev.shape}")
    if fwd.ndim != 2 or fwd.shape[1] != levels.size:
        raise ValueError(
            f"model must return (n_cells, {levels.size}=n_levels); got shape {fwd.shape}"
        )
    ct = np.asarray(center_celltypes, dtype=object).ravel()
    if ct.size != fwd.shape[0]:
        raise ValueError(
            f"center_celltypes length {ct.size} != n_cells {fwd.shape[0]} (row-order misalignment)"
        )

    valid = np.all(np.isfinite(fwd), axis=1) & np.all(np.isfinite(rev), axis=1)
    fwd, rev, ct = fwd[valid], rev[valid], ct[valid]
    if fwd.shape[0] == 0:
        return []

    prop = np.broadcast_to(levels, fwd.shape).reshape(-1)
    fwd_f = fwd.reshape(-1)
    rev_f = rev.reshape(-1)
    ct_rows = np.repeat(ct, levels.size)
    return celltype_ces(
        prop, fwd_f, rev_f, ct_rows,
        term=term, min_cells=min_cells,
        calibrate=calibrate, n_perm=n_perm, conf=conf, seed=seed,
    )


def run_benchmark_by_celltype(
    model: PerturbationModel,
    bench,
    center_celltypes: np.ndarray,
    levels: np.ndarray | None = None,
    n_levels: int = 10,
    terms: list[str] | None = None,
    min_cells: int = 50,
    calibrate: bool = True,
    n_perm: int = 499,
    conf: float = 0.95,
    seed: int = 0,
):
    """Receiver-cell-type-resolved benchmark: one row per (term, receiver celltype).

    The pooled :func:`run_benchmark` is untouched; this is the Tier-2 win that is native to the
    data, neither SpatialProp's ``run_go_causal_eval`` nor ``abuendia/spatial-prop`` ships
    per-celltype CES, yet the model's center cell types make it pure aggregation (no GPU, no
    re-run). BH-FDR q-values are computed across **all** (term, celltype) cells; under-powered
    cells (NaN p-value) are carried through the correction unchanged.
    """
    from tessera.aggregate import benchmark_dataframe  # local import avoids a cycle
    from tessera.calibration import bh_fdr

    if levels is None:
        levels = perturbation_grid(n_levels)
    term_list = terms if terms is not None else bench.terms

    results: list[CESResult] = []
    for t in term_list:
        production, response = bench.pairs(t)
        results.extend(
            run_term_celltype(
                model, production, response, levels, center_celltypes,
                term=t, min_cells=min_cells,
                calibrate=calibrate, n_perm=n_perm, conf=conf, seed=seed,
            )
        )

    if calibrate and results:
        pvals = np.array([r.pvalue if r.pvalue is not None else np.nan for r in results])
        qvals = bh_fdr(pvals)
        for r, q in zip(results, qvals, strict=True):
            r.qvalue = float(q) if np.isfinite(q) else None

    return benchmark_dataframe(results)
