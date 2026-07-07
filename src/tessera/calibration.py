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
                                     2024] -- near-nominal Type-I at small N.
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
    set-level statistic relative to the independence assumption -- the reason a random-gene-set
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
    the relationship to the fixed level vector -- a correlation-aware null, in contrast to a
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
    the thousands of cells as an independent draw) is far too tight -- the pseudoreplication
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
    CES and treats the G cluster means as equally-precise i.i.d. draws on G-1 df -- correct, but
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

    if not np.isfinite(est) or not np.isfinite(se) or se <= 0:
        # The mixed fit failed or its fixed-effect SE degenerated (random-effect variance at the
        # boundary -- clusters agree almost exactly). Fall back to the between-cluster (pseudobulk)
        # SE so the interval stays honest rather than NaN: aggregate per-cell CES to cluster means
        # and take their spread. The conservative reduction of the mixed model when re_var -> 0.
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


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values; NaN p-values pass through as NaN."""
    p = np.asarray(pvalues, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    finite = np.isfinite(p)
    if finite.any():
        q[finite] = multipletests(p[finite], method="fdr_bh")[1]
    return q
