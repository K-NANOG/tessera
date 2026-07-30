"""Calibration for the Causality Enrichment Score.

CES = rho_forward - rho_reverse is a *difference of two dependent, overlapping* Spearman
correlations: forward and reverse both correlate against the same perturbation-level variable.
That dependence is exactly why a naive interval is wrong and why a random-gene-set resampling
null is invalid (gene sets are internally correlated). This module supplies:

- ``spearman``                       faithful Spearman (0.0 on degenerate input), matching the
                                     benchmark's ``compute_spearman``.
- ``zou2007_difference_ci``          CI for the difference of two overlapping dependent
                                     correlations [Zou 2007], on Fisher-z Spearman rhos.
- ``studentized_permutation_pvalue`` jackknife-studentized permutation test [cf. Yu & Hutson
                                     2024], near-nominal Type-I at small N.
- ``permutation_pvalue_ces``         permutation test for CES itself (permute the level labels).
- ``camera_vif`` / ``rotation_null_ces``  inter-correlation-aware nulls [Wu & Smyth 2012;
                                     Langsrud 2005], *not* random-gene resampling.
- ``bh_fdr``                         Benjamini-Hochberg q-values across the 133 interactions.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from scipy.stats import norm, spearmanr
from statsmodels.stats.multitest import multipletests

_CLIP = 0.999999  # keep correlations off +/-1 before atanh


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation, flattening inputs and masking non-finite pairs.

    Returns 0.0 for fewer than two valid points or a degenerate (constant) input, matching the
    benchmark's ``compute_spearman`` convention.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else 0.0


def fisher_z(r: float | np.ndarray) -> float | np.ndarray:
    """Fisher z-transform ``arctanh(r)`` (correlations clipped off +/-1)."""
    r = np.clip(r, -_CLIP, _CLIP)
    return np.arctanh(r)


def inv_fisher_z(z: float | np.ndarray) -> float | np.ndarray:
    """Inverse Fisher z-transform ``tanh(z)``."""
    return np.tanh(z)


def overlap_corr_of_corrs(r_jk: float, r_jh: float, r_kh: float) -> float:
    """Asymptotic correlation between two *overlapping* sample correlations sharing index j.

    r_jk = corr(j, k), r_jh = corr(j, h), r_kh = corr(k, h). Steiger (1980) / Pearson-Filon
    formula; used by Zou's CI for the difference r_jk - r_jh.
    """
    det = (1.0 - r_jk**2) * (1.0 - r_jh**2)
    if det <= 1e-12:
        return 0.0
    num = r_kh * (1.0 - r_jk**2 - r_jh**2) - 0.5 * r_jk * r_jh * (1.0 - r_jk**2 - r_jh**2 - r_kh**2)
    return float(num / det)


class DifferenceCI(NamedTuple):
    estimate: float
    low: float
    high: float


def zou2007_difference_ci(
    r_jk: float,
    r_jh: float,
    r_kh: float,
    n: int,
    conf: float = 0.95,
    var_factor: float = 1.0,
) -> DifferenceCI:
    """Zou (2007) CI for the difference of two overlapping dependent correlations.

    For CES: ``r_jk`` = rho_forward, ``r_jh`` = rho_reverse, ``r_kh`` = corr(forward, reverse),
    ``n`` = number of (cell x level) points. Built from per-correlation Fisher-z intervals and
    the overlap correlation, via the MOVER form used by R's ``cocor``.

    ``var_factor`` scales the Fisher-z standard error ``sqrt(var_factor / (n - 3))``: 1.0
    matches cocor's default; 1.06 applies the Bonett-Wright Spearman correction.
    """
    if n <= 3:
        raise ValueError("need n > 3 for a Fisher-z interval")
    z_crit = norm.ppf(1.0 - (1.0 - conf) / 2.0)
    se = np.sqrt(var_factor / (n - 3))

    def _ci(r: float) -> tuple[float, float]:
        z = fisher_z(r)
        return float(inv_fisher_z(z - z_crit * se)), float(inv_fisher_z(z + z_crit * se))

    l_jk, u_jk = _ci(r_jk)
    l_jh, u_jh = _ci(r_jh)
    c = overlap_corr_of_corrs(r_jk, r_jh, r_kh)

    est = r_jk - r_jh
    lower_term = (r_jk - l_jk) ** 2 + (u_jh - r_jh) ** 2 - 2.0 * c * (r_jk - l_jk) * (u_jh - r_jh)
    upper_term = (u_jk - r_jk) ** 2 + (r_jh - l_jh) ** 2 - 2.0 * c * (u_jk - r_jk) * (r_jh - l_jh)
    low = est - np.sqrt(max(lower_term, 0.0))
    high = est + np.sqrt(max(upper_term, 0.0))
    return DifferenceCI(float(est), float(low), float(high))


def _spearman_jackknife_se(x: np.ndarray, y: np.ndarray) -> float:
    """Delete-1 jackknife SE of the Spearman correlation."""
    n = x.size
    if n < 4:
        return 0.0
    vals = np.empty(n, dtype=float)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        keep[i] = False
        vals[i] = spearman(x[keep], y[keep])
        keep[i] = True
    mean = vals.mean()
    return float(np.sqrt((n - 1) / n * np.sum((vals - mean) ** 2)))


def studentized_permutation_pvalue(
    x: np.ndarray,
    y: np.ndarray,
    n_perm: int = 999,
    seed: int = 0,
    studentize: bool = True,
    alternative: str = "two-sided",
) -> float:
    """Permutation p-value for a single Spearman correlation, jackknife-studentized.

    Studentizing by the (configuration-dependent) jackknife SE gives near-nominal Type-I error
    even at small N [cf. Yu & Hutson 2024]. ``alternative`` in {"two-sided","greater","less"}.
    Studentization auto-disables above N=400 (cost) with a warning.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = x.size
    if n < 4:
        return float("nan")
    if studentize and n > 400:
        warnings.warn("studentize disabled for N>400 (cost); using unstudentized rho", stacklevel=2)
        studentize = False

    def stat(yy: np.ndarray) -> float:
        r = spearman(x, yy)
        if not studentize:
            return r
        se = _spearman_jackknife_se(x, yy)
        return r / se if se > 0 else 0.0

    obs = stat(y)
    rng = np.random.default_rng(seed)
    count = 1  # +1 (include observed) for a valid Monte-Carlo p-value
    for _ in range(n_perm):
        p = stat(rng.permutation(y))
        if alternative == "two-sided":
            count += abs(p) >= abs(obs)
        elif alternative == "greater":
            count += p >= obs
        else:
            count += p <= obs
    return count / (n_perm + 1)


def permutation_pvalue_ces(
    prop: np.ndarray,
    fwd: np.ndarray,
    rev: np.ndarray,
    n_perm: int = 999,
    seed: int = 0,
    studentize: bool = False,
    alternative: str = "greater",
) -> float:
    """Permutation p-value for CES, permuting the perturbation-level labels.

    Under the null of no level effect, the level vector is exchangeable; permuting ``prop`` and
    recomputing ``CES = spearman(prop, fwd) - spearman(prop, rev)`` preserves corr(fwd, rev).
    Default ``alternative="greater"`` tests for positive (causal) CES. ``studentize`` divides by
    the delete-1 jackknife SE of CES (auto-off above N=300).
    """
    prop = np.asarray(prop, dtype=float).ravel()
    fwd = np.asarray(fwd, dtype=float).ravel()
    rev = np.asarray(rev, dtype=float).ravel()
    m = np.isfinite(prop) & np.isfinite(fwd) & np.isfinite(rev)
    prop, fwd, rev = prop[m], fwd[m], rev[m]
    n = prop.size
    if n < 4:
        return float("nan")
    if studentize and n > 300:
        warnings.warn("studentize disabled for N>300 (cost)", stacklevel=2)
        studentize = False

    def ces_of(p: np.ndarray) -> float:
        c = spearman(p, fwd) - spearman(p, rev)
        if not studentize:
            return c
        keep = np.ones(n, dtype=bool)
        vals = np.empty(n, dtype=float)
        for i in range(n):
            keep[i] = False
            vals[i] = spearman(p[keep], fwd[keep]) - spearman(p[keep], rev[keep])
            keep[i] = True
        se = np.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2))
        return c / se if se > 0 else 0.0

    obs = ces_of(prop)
    rng = np.random.default_rng(seed)
    count = 1
    for _ in range(n_perm):
        p = ces_of(rng.permutation(prop))
        if alternative == "two-sided":
            count += abs(p) >= abs(obs)
        elif alternative == "greater":
            count += p >= obs
        else:
            count += p <= obs
    return count / (n_perm + 1)


def camera_vif(mean_inter_gene_corr: float, set_size: int) -> float:
    """CAMERA variance inflation factor ``1 + (m - 1) * rho_bar`` [Wu & Smyth 2012].

    Quantifies how much the within-set inter-gene correlation inflates the variance of a
    set-level statistic relative to the independence assumption, the reason a random-gene-set
    resampling null is anticonservative.
    """
    if set_size < 1:
        raise ValueError("set_size must be >= 1")
    return float(1.0 + (set_size - 1) * mean_inter_gene_corr)


def vif_adjusted_pvalue(r: float, n: int, vif: float = 1.0) -> float:
    """Two-sided p-value for H0: rho=0 using a VIF-inflated Fisher-z standard error."""
    if n <= 3:
        return float("nan")
    se = np.sqrt(vif / (n - 3))
    z = fisher_z(r) / se
    return float(2.0 * norm.sf(abs(z)))


def _random_orthonormal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-distributed n x n orthonormal matrix via sign-corrected QR."""
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def rotation_null_ces(
    levels: np.ndarray,
    fwd: np.ndarray,
    rev: np.ndarray,
    n_rot: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """Rotation null for CES that preserves the forward/reverse covariance [Langsrud 2005].

    Rotating the centered (forward, reverse) response columns by a shared random orthonormal
    matrix preserves their covariance (so corr(forward, reverse) is retained) while randomizing
    the relationship to the fixed level vector, a correlation-aware null, in contrast to a
    random-gene-set resampling null which destroys that structure and is anticonservative.

    Note: with real expression you would rotate the gene x cell residual matrix to preserve the
    full inter-gene correlation; this model-agnostic form rotates at the response-summary level.
    Returns an array of ``n_rot`` null CES values.
    """
    levels = np.asarray(levels, dtype=float).ravel()
    fwd = np.asarray(fwd, dtype=float).ravel()
    rev = np.asarray(rev, dtype=float).ravel()
    m = np.isfinite(levels) & np.isfinite(fwd) & np.isfinite(rev)
    levels, fwd, rev = levels[m], fwd[m], rev[m]
    n = levels.size
    if n < 4:
        return np.array([], dtype=float)
    if n > 400:
        warnings.warn(
            "rotation_null_ces is O(n^3) per draw; consider subsampling for N>400",
            stacklevel=2,
        )
    cols = np.column_stack([fwd - fwd.mean(), rev - rev.mean()])
    rng = np.random.default_rng(seed)
    out = np.empty(n_rot, dtype=float)
    for k in range(n_rot):
        rot = _random_orthonormal(n, rng) @ cols
        out[k] = spearman(levels, rot[:, 0]) - spearman(levels, rot[:, 1])
    return out


class ClusterCI(NamedTuple):
    """Cluster-robust CES inference: the independent unit is the cluster, not the cell."""

    ces: float           # point estimate = mean of the per-cluster CES values
    low: float           # between-cluster t-interval
    high: float
    pvalue: float        # one-sample t-test of the per-cluster CES against 0
    n_clusters: int      # the *effective* number of independent units
    naive_cells: int     # the pseudoreplicated count (cells) the naive interval would use
    per_cluster: tuple   # the per-cluster CES values


class MixedCI(NamedTuple):
    """Mixed-effects CES inference: the cell is the modelled unit, the cluster a random effect.

    The NEBULA-class analogue of :class:`ClusterCI`. Where the pseudobulk t-interval collapses
    each cluster to one CES and treats the G means as equally-precise draws, this keeps the cell
    as the unit and absorbs the spatial/biological correlation into a per-cluster random intercept.
    """

    ces: float           # fixed-effect intercept = population mean per-cell CES (shrinkage-aware)
    low: float           # Wald interval on the fixed intercept
    high: float
    pvalue: float        # test of the fixed intercept against 0
    n_clusters: int      # number of random-effect groups
    n_cells: int         # number of cells (the modelled observations)
    re_var: float        # estimated between-cluster (random-intercept) variance
    converged: bool      # whether the mixed-model optimiser converged


def _stable_unique(values: np.ndarray) -> list:
    seen: dict = {}
    for v in values:
        if v not in seen:
            seen[v] = None
    return list(seen)


def cluster_ces_inference(
    prop: np.ndarray,
    fwd: np.ndarray,
    rev: np.ndarray,
    cluster: np.ndarray,
    *,
    conf: float = 0.95,
    min_cells_per_cluster: int = 10,
    alternative: str = "greater",
) -> ClusterCI:
    """Spatially-valid CES inference: treat the *cluster* (e.g. animal/region) as the unit.

    Cells in a tissue are spatially autocorrelated, so the naive interval (which counts each of
    the thousands of cells as an independent draw) is far too tight, the pseudoreplication
    failure [Squair et al. 2021]. The fix is to compute CES *within* each cluster, then take the
    standard error from the **between-cluster** spread: thousands of correlated cells collapse to
    a handful of genuinely independent biological replicates. With G clusters the interval is a
    Student-t interval on G-1 df, and the p-value is a one-sample t-test of the per-cluster CES
    against zero. A signal carried by one cluster (the pseudoreplication trap) gets a wide
    between-cluster spread and is correctly judged non-significant, where the naive test is fooled.

    ``cluster`` is the per-row cluster label aligned to ``prop``/``fwd``/``rev`` (e.g. the source
    animal of each cell, broadcast across perturbation levels). Clusters with fewer than
    ``min_cells_per_cluster`` cells are dropped as under-powered.
    """
    prop = np.asarray(prop, dtype=float).ravel()
    fwd = np.asarray(fwd, dtype=float).ravel()
    rev = np.asarray(rev, dtype=float).ravel()
    cluster = np.asarray(cluster, dtype=object).ravel()
    n = prop.size
    if not (fwd.size == rev.size == cluster.size == n):
        raise ValueError(
            f"length mismatch: prop={n}, fwd={fwd.size}, rev={rev.size}, cluster={cluster.size}"
        )
    valid = np.isfinite(prop) & np.isfinite(fwd) & np.isfinite(rev)
    prop, fwd, rev, cluster = prop[valid], fwd[valid], rev[valid], cluster[valid]
    n_levels = int(np.unique(prop).size) if prop.size else 0
    naive_cells = int(prop.size // n_levels) if n_levels else 0

    per: list[float] = []
    for g in _stable_unique(cluster):
        mask = cluster == g
        cells_g = int(int(mask.sum()) // n_levels) if n_levels else 0
        if cells_g < min_cells_per_cluster:
            continue
        per.append(spearman(prop[mask], fwd[mask]) - spearman(prop[mask], rev[mask]))

    g = len(per)
    arr = np.asarray(per, dtype=float)
    if g < 2:
        mean = float(arr.mean()) if g else float("nan")
        return ClusterCI(mean, float("nan"), float("nan"), float("nan"), g, naive_cells, tuple(per))

    from scipy.stats import t as _t

    mean = float(arr.mean())
    se = float(arr.std(ddof=1)) / np.sqrt(g)
    if se == 0.0:
        ok = (mean > 0 and alternative == "greater") or (mean < 0 and alternative == "less") \
            or (mean != 0 and alternative == "two-sided")
        return ClusterCI(mean, mean, mean, 0.0 if ok else 1.0, g, naive_cells, tuple(per))
    tcrit = float(_t.ppf(1 - (1 - conf) / 2, g - 1))
    tstat = mean / se
    if alternative == "greater":
        pvalue = float(_t.sf(tstat, g - 1))
    elif alternative == "less":
        pvalue = float(_t.cdf(tstat, g - 1))
    else:
        pvalue = float(2 * _t.sf(abs(tstat), g - 1))
    return ClusterCI(mean, mean - tcrit * se, mean + tcrit * se, pvalue, g, naive_cells, tuple(per))


def _percell_ces(
    prop: np.ndarray,
    fwd: np.ndarray,
    rev: np.ndarray,
    cell: np.ndarray,
    cluster: np.ndarray,
    min_levels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell CES (``spearman(prop, fwd) - spearman(prop, rev)`` over a cell's own levels).

    Returns ``(ces_values, cluster_of_cell)`` over cells that span at least ``min_levels`` distinct
    perturbation levels. Cell order is first-appearance stable.
    """
    by_cell: dict = {}
    for i, c in enumerate(cell):
        by_cell.setdefault(c, []).append(i)
    ces_vals: list[float] = []
    clu: list = []
    for idx in by_cell.values():
        ii = np.asarray(idx)
        if np.unique(prop[ii]).size < min_levels:
            continue
        ces_vals.append(spearman(prop[ii], fwd[ii]) - spearman(prop[ii], rev[ii]))
        clu.append(cluster[ii[0]])
    return np.asarray(ces_vals, dtype=float), np.asarray(clu, dtype=object)


def mixed_ces_inference(
    prop: np.ndarray,
    fwd: np.ndarray,
    rev: np.ndarray,
    cluster: np.ndarray,
    cell: np.ndarray,
    *,
    conf: float = 0.95,
    min_levels: int = 4,
    alternative: str = "greater",
) -> MixedCI:
    """Mixed-effects (NEBULA-class) CES inference: per-cell CES with a cluster random intercept.

    The pseudobulk t-interval (:func:`cluster_ces_inference`) collapses each cluster to a single
    CES and treats the G cluster means as equally-precise i.i.d. draws on G-1 df, correct, but
    it discards within-cluster information and leans on a Normal assumption that is shaky at G=4,
    and it down-weights nothing for clusters estimated from very few cells. This estimator instead
    keeps the *cell* as the modelled unit and absorbs the spatial/biological correlation into a
    per-cluster random intercept, exactly as a single-cell mixed model (e.g. NEBULA) absorbs the
    subject effect. It handles unequal cluster sizes and propagates within-cluster variance.

    Returns the fixed-effect intercept (the population CES), its Wald interval and p-value (under
    ``alternative``), the number of groups/cells, the estimated between-cluster variance, and the
    optimiser's convergence flag. Degenerate inputs (or a failed fit) return NaNs with
    ``converged=False`` rather than raising.
    """
    prop = np.asarray(prop, dtype=float).ravel()
    fwd = np.asarray(fwd, dtype=float).ravel()
    rev = np.asarray(rev, dtype=float).ravel()
    cluster = np.asarray(cluster, dtype=object).ravel()
    cell = np.asarray(cell, dtype=object).ravel()
    n = prop.size
    if not (fwd.size == rev.size == cluster.size == cell.size == n):
        raise ValueError("length mismatch among prop/fwd/rev/cluster/cell")
    valid = np.isfinite(prop) & np.isfinite(fwd) & np.isfinite(rev)
    prop, fwd, rev, cluster, cell = prop[valid], fwd[valid], rev[valid], cluster[valid], cell[valid]

    ces_vals, clu = _percell_ces(prop, fwd, rev, cell, cluster, min_levels)
    n_cells = int(ces_vals.size)
    n_clusters = int(np.unique(clu).size) if n_cells else 0
    _nan = MixedCI(float("nan"), float("nan"), float("nan"), float("nan"),
                   n_clusters, n_cells, float("nan"), False)
    if n_clusters < 2 or n_cells < 3:
        return _nan

    from scipy.stats import t as _t

    est = se = float("nan")
    re_var = float("nan")
    converged = False
    try:
        from statsmodels.regression.mixed_linear_model import MixedLM

        # integer-code the group labels (MixedLM wants groups as a flat array)
        _codes = {g: k for k, g in enumerate(_stable_unique(clu))}
        groups = np.array([_codes[g] for g in clu])
        exog = np.ones((n_cells, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = MixedLM(ces_vals, exog, groups=groups).fit(reml=True, method="lbfgs")
        est = float(np.asarray(res.fe_params)[0])
        se = float(np.asarray(res.bse_fe)[0])
        re_var = float(np.asarray(res.cov_re)[0, 0])
        converged = bool(res.converged)
    except Exception:
        pass  # fall through to the pseudobulk fallback below

    # A standard error is only usable if it is on the scale of the data. CES is a difference of two
    # correlations, so it is bounded on [-2, 2], and the standard error of its mean cannot exceed
    # the spread of the per-cell values themselves. A fit that says otherwise has diverged even when
    # the optimiser claims convergence and the number is finite and positive, which is how a
    # boundary solution once returned an interval of plus-or-minus 1.4e7 with ``converged=True``.
    scale = float(ces_vals.std(ddof=1)) if n_cells > 1 else 0.0
    if np.isfinite(se) and se > 0 and np.isfinite(scale) and se > scale:
        est = se = float("nan")
        converged = False

    if not np.isfinite(est) or not np.isfinite(se) or se <= 0:
        # The mixed fit failed, diverged, or its fixed-effect SE degenerated (random-effect variance
        # at the boundary, clusters agree almost exactly). Fall back to the between-cluster
        # (pseudobulk) SE so the interval stays honest rather than NaN: aggregate per-cell CES to
        # cluster means and take their spread. The conservative reduction of the mixed model when
        # re_var -> 0.
        means = np.array([ces_vals[clu == g].mean() for g in _stable_unique(clu)], dtype=float)
        if means.size < 2:
            return _nan
        se = float(means.std(ddof=1)) / np.sqrt(means.size)
        if not np.isfinite(se) or se <= 0:
            return _nan
        est = float(means.mean())
        converged = False

    # Reference the Wald statistic to a t on G-1 df, not a Normal: at the handful of biological
    # replicates a tissue actually has (G=4 here), the z approximation is anti-conservative. This
    # matches the pseudobulk t-interval's df family and pulls the small-G error rate to ~nominal.
    df = max(n_clusters - 1, 1)
    tcrit = float(_t.ppf(1.0 - (1.0 - conf) / 2.0, df))
    tstat = est / se
    if alternative == "greater":
        pvalue = float(_t.sf(tstat, df))
    elif alternative == "less":
        pvalue = float(_t.cdf(tstat, df))
    else:
        pvalue = float(2.0 * _t.sf(abs(tstat), df))
    return MixedCI(est, est - tcrit * se, est + tcrit * se, pvalue,
                   n_clusters, n_cells, re_var, converged)


class CrossedCI(NamedTuple):
    """CES inference for a *crossed* replicate design: two grouping factors, neither nested.

    Where :class:`ClusterCI` and :class:`MixedCI` each recognise one grouping, this recognises
    two that cross (in the aging-coronal test split, four animals by four regions, every region
    sampled in every animal). Clustering on one factor alone leaves the other factor's variance
    in the residual, so a one-way interval on region is not conservative with respect to animal
    and vice versa: it is simply blind to it.
    """

    ces: float           # fixed-effect intercept = population mean per-cell CES
    low: float           # Wald interval, referenced to t on min(G_a, G_b) - 1 df
    high: float
    pvalue: float        # test of the fixed intercept against 0
    n_a: int             # levels of the first grouping factor (e.g. animals)
    n_b: int             # levels of the second (e.g. regions)
    n_cells: int         # cells contributing a per-cell CES
    var_a: float         # estimated between-level variance for factor a
    var_b: float         # ... and for factor b
    converged: bool      # False if the crossed fit failed and the fallback interval was used


def crossed_ces_inference(
    prop: np.ndarray,
    fwd: np.ndarray,
    rev: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
    cell: np.ndarray,
    *,
    conf: float = 0.95,
    min_levels: int = 4,
    alternative: str = "greater",
    min_cells_per_level: int = 1,
) -> CrossedCI:
    """CES inference with two *crossed* random intercepts (e.g. animal and region).

    :func:`cluster_ces_inference` and :func:`mixed_ces_inference` each model a single grouping.
    That is the right shape when the design is nested, where the outer factor is the replicate and
    the inner one is a subdivision of it. It is the wrong shape when the two factors cross, which
    is what the aging-coronal test split actually is: four animals spanning four brain regions,
    every region present in every animal, and the animals additionally differing in age. Clustering
    on region there absorbs the region effect and leaves the animal effect in the residual, so the
    interval answers "is this consistent across regions, pooling animals" when the biological claim
    needing support is consistency across *animals*. Fitting both factors as crossed random
    intercepts on the per-cell CES answers both at once, and reports each variance component so the
    two sources are visible rather than confounded.

    Use :func:`tessera.crossing_table` first: if the design turns out nested, prefer the one-way
    estimators, which are better conditioned at these group counts.

    ``group_a``/``group_b``/``cell`` are per-row labels aligned to ``prop``/``fwd``/``rev``. The
    interval is a Wald interval referenced to a t on ``min(G_a, G_b) - 1`` df: with a handful of
    levels per factor the Normal reference is anti-conservative, and the smaller factor is what
    limits the information about the intercept.

    If the crossed fit does not converge or diverges, the estimator **abstains completely**: it
    reports the point estimate, sets ``converged=False``, and returns NaN for the p-value, the
    interval and both variance components. Nothing significance-shaped is published from a fit that
    did not fit. ``min_cells_per_level`` drops under-powered levels on both factors before fitting,
    so this estimator and :func:`cluster_ces_inference` can be run over the same level set.

    **Symmetry holds only where the fit converges.** With both orderings converged, the estimate,
    the interval, the p-value and the swapped variance components agree to floating-point (verified
    to ~1e-10). Convergence *itself* is not symmetric: the likelihood and the optimiser start are
    symmetric, so a differing convergence flag is floating-point path noise in the concatenated
    design, and on the aging-coronal benchmark two interactions decide one way and abstain the
    other. At four levels per factor the decide-or-abstain boundary is therefore partly set by
    numerical path rather than by data, which is a reason to read the abstention rate as a property
    of the design's power and not as a per-interaction judgement.

    Note that no ordering is claimed against :func:`cluster_ces_inference`, which computes one CES
    per cluster from pooled points: that is a different estimand, not a looser version of this one,
    and counts from the two are not comparable without an explicit ablation.
    """
    prop = np.asarray(prop, dtype=float).ravel()
    fwd = np.asarray(fwd, dtype=float).ravel()
    rev = np.asarray(rev, dtype=float).ravel()
    group_a = np.asarray(group_a, dtype=object).ravel()
    group_b = np.asarray(group_b, dtype=object).ravel()
    cell = np.asarray(cell, dtype=object).ravel()
    n = prop.size
    if not (fwd.size == rev.size == group_a.size == group_b.size == cell.size == n):
        raise ValueError("length mismatch among prop/fwd/rev/group_a/group_b/cell")
    valid = np.isfinite(prop) & np.isfinite(fwd) & np.isfinite(rev)
    prop, fwd, rev = prop[valid], fwd[valid], rev[valid]
    group_a, group_b, cell = group_a[valid], group_b[valid], cell[valid]

    # Per-cell CES, carrying both labels through. _percell_ces threads one label; run it twice
    # over the same cells so the two label vectors stay aligned to the same CES values.
    ces_vals, lab_a = _percell_ces(prop, fwd, rev, cell, group_a, min_levels)
    _, lab_b = _percell_ces(prop, fwd, rev, cell, group_b, min_levels)

    # Drop under-powered levels on BOTH factors, matching the floor the one-way estimator applies.
    # Without this the crossed model silently keeps levels that `cluster_ces_inference` refused,
    # so the two arms are not scored over the same level set and no comparison between their
    # counts is level-for-level.
    if min_cells_per_level > 1:
        for _ in range(2):  # dropping on one factor can push the other below the floor
            keep = np.ones(ces_vals.size, dtype=bool)
            for labels in (lab_a, lab_b):
                counts: dict = {}
                for lab in labels:
                    counts[lab] = counts.get(lab, 0) + 1
                keep &= np.array([counts[lab] >= min_cells_per_level for lab in labels], dtype=bool)
            if keep.all():
                break
            ces_vals, lab_a, lab_b = ces_vals[keep], lab_a[keep], lab_b[keep]

    n_cells = int(ces_vals.size)
    levels_a = _stable_unique(lab_a) if n_cells else []
    levels_b = _stable_unique(lab_b) if n_cells else []
    n_a, n_b = len(levels_a), len(levels_b)
    _nan = CrossedCI(float("nan"), float("nan"), float("nan"), float("nan"),
                     n_a, n_b, n_cells, float("nan"), float("nan"), False)
    if n_a < 2 or n_b < 2 or n_cells < 3:
        return _nan

    from scipy.stats import t as _t

    est = se = float("nan")
    var_a = var_b = float("nan")
    converged = False
    try:
        from statsmodels.regression.mixed_linear_model import MixedLM, VCSpec

        # Crossed random effects in MixedLM: put every cell in ONE group, then give that group two
        # variance components whose design matrices are the indicators of each factor. This is the
        # standard encoding for crossed effects and avoids a formula/patsy round-trip.
        def _dummies(labels: np.ndarray, levels: list) -> np.ndarray:
            codes = {lab: i for i, lab in enumerate(levels)}
            mat = np.zeros((labels.size, len(levels)), dtype=float)
            mat[np.arange(labels.size), [codes[v] for v in labels]] = 1.0
            return mat

        vc = VCSpec(
            names=["a", "b"],
            colnames=[[str(x) for x in levels_a], [str(x) for x in levels_b]],
            mats=[[_dummies(lab_a, levels_a)], [_dummies(lab_b, levels_b)]],
        )
        groups = np.zeros(n_cells, dtype=int)
        exog = np.ones((n_cells, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Let statsmodels run its own optimiser cascade: a single forced optimiser stalls on
            # the boundary solutions that a null interaction produces.
            res = MixedLM(ces_vals, exog, groups=groups, exog_vc=vc).fit(reml=True)
        if bool(res.converged):
            _est = float(np.asarray(res.fe_params)[0])
            _se = float(np.asarray(res.bse_fe)[0])
            # With exog_vc the variance components live in ``vcomp`` (one per VCSpec name);
            # ``cov_re`` is empty in this parameterisation, so read vcomp, in VCSpec name order.
            vcomp = np.asarray(res.vcomp, dtype=float).ravel()
            _var_a, _var_b = float(vcomp[0]), float(vcomp[1])
            # The same divergence guard `mixed_ces_inference` applies: CES is bounded on [-2, 2],
            # so the standard error of its mean cannot exceed the spread of the per-cell values.
            # A fit reporting otherwise has diverged whatever the optimiser claims. Every value is
            # committed together, and only after the guard, so a partially-read fit can never be
            # published with converged=True.
            _scale = float(ces_vals.std(ddof=1)) if n_cells > 1 else 0.0
            if np.isfinite(_se) and 0 < _se <= _scale and np.isfinite(_est):
                est, se, var_a, var_b, converged = _est, _se, _var_a, _var_b, True
    except Exception:
        pass  # fall through to abstention below

    df = max(min(n_a, n_b) - 1, 1)
    tcrit = float(_t.ppf(1.0 - (1.0 - conf) / 2.0, df))

    if not converged or not np.isfinite(est) or not np.isfinite(se) or se <= 0:
        # The crossed fit is unavailable, unconverged, or diverged, so this estimator ABSTAINS
        # COMPLETELY: it reports the point estimate and withholds BOTH the p-value and the interval.
        #
        # An earlier version withheld only the p-value and still published the wider of the two
        # one-way between-level intervals as "descriptive". That was measured on the real benchmark
        # and is anti-conservative for this estimand, since each one-way analysis recognises a
        # single factor while the crossed model recognises both: the fallback widths were 0.44 and
        # 0.23 against 0.98 and 0.90 from the converged fit. Worse, 6 of 10 abstained interactions
        # then carried an interval EXCLUDING zero, in the same columns as trustworthy fits, so a
        # reader taking the interval rather than the q-value would have counted 8 survivors instead
        # of 2 -- four of them from fits this estimator had just declared untrustworthy. Withholding
        # the p-value while publishing a significance-shaped interval is not abstention. There is no
        # honest interval to offer when the model that defines the estimand did not fit, so none is
        # offered, and ``converged=False`` marks why.
        means = np.array([ces_vals[lab_a == g].mean() for g in levels_a], dtype=float)
        best_est = float(means.mean()) if means.size >= 2 else float("nan")
        if not np.isfinite(best_est):
            return _nan
        return CrossedCI(best_est, float("nan"), float("nan"), float("nan"),
                         n_a, n_b, n_cells, float("nan"), float("nan"), False)

    tstat = est / se
    if alternative == "greater":
        pvalue = float(_t.sf(tstat, df))
    elif alternative == "less":
        pvalue = float(_t.cdf(tstat, df))
    else:
        pvalue = float(2.0 * _t.sf(abs(tstat), df))
    return CrossedCI(est, est - tcrit * se, est + tcrit * se, pvalue,
                     n_a, n_b, n_cells, var_a, var_b, converged)


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaN p-values pass through as NaN."""
    p = np.asarray(pvalues, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    finite = np.isfinite(p)
    if finite.any():
        q[finite] = multipletests(p[finite], method="fdr_bh")[1]
    return q
