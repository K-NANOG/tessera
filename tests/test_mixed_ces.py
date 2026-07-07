"""Tests for mixed-effects (NEBULA-class) CES inference.

Mirrors the pseudoreplication discipline of ``test_cluster_ces.py``: a signal carried by ONE
cluster must not be called significant, while a signal shared by all clusters must be. The mixed
model keeps the cell as the unit and absorbs the cluster as a random intercept.
All torch-free.
"""

from __future__ import annotations

import numpy as np

from tessera.calibration import mixed_ces_inference


def _levels(n_levels=10):
    return np.power(10.0, np.linspace(0, 1, n_levels))


def _cluster_block(cluster_id, cell_start, n_cells, slope, n_levels=10, seed=0):
    """One cluster: each cell's forward response rises with `slope`, reverse flat. Per-cell rows."""
    rng = np.random.default_rng(seed)
    levels = _levels(n_levels)
    lev_c = levels - levels.mean()
    P, F, R, CL, CE = [], [], [], [], []
    for k in range(n_cells):
        sf = slope + rng.normal(0, 0.01)
        F.append(1.0 + sf * lev_c + rng.normal(0, 0.01, n_levels))
        R.append(1.0 + rng.normal(0, 0.01, n_levels))
        P.append(levels)
        CL.append(np.full(n_levels, cluster_id, dtype=object))
        CE.append(np.full(n_levels, cell_start + k, dtype=object))
    return (np.concatenate(P), np.concatenate(F), np.concatenate(R),
            np.concatenate(CL), np.concatenate(CE))


def _stack(blocks):
    return tuple(np.concatenate([b[i] for b in blocks]) for i in range(5))


def test_all_clusters_agree_is_significant():
    blocks = [_cluster_block(g, g * 20, 20, slope=0.5, seed=g) for g in range(4)]
    p, f, r, cl, ce = _stack(blocks)
    res = mixed_ces_inference(p, f, r, cl, ce, alternative="greater")
    assert res.n_clusters == 4
    assert res.n_cells == 80
    assert res.ces > 0.3
    assert res.low > 0.0          # one-sided lower bound clears zero
    assert res.pvalue < 0.05


def test_single_cluster_signal_is_not_significant():
    # one cluster carries a strong signal, three are flat -> between-cluster spread is huge
    blocks = [_cluster_block(0, 0, 20, slope=2.0, seed=0)]
    blocks += [_cluster_block(g, g * 20, 20, slope=0.0, seed=g) for g in range(1, 4)]
    p, f, r, cl, ce = _stack(blocks)
    res = mixed_ces_inference(p, f, r, cl, ce, alternative="greater")
    # the random intercept absorbs the lone cluster; the fixed effect is not significant
    assert not (res.low > 0.0) or res.pvalue >= 0.05


def test_degenerate_returns_nan_not_raise():
    p, f, r, cl, ce = _cluster_block(0, 0, 20, slope=0.5, seed=0)  # a single cluster
    res = mixed_ces_inference(p, f, r, cl, ce)
    assert res.n_clusters == 1
    assert np.isnan(res.ces)
    assert res.converged is False


def test_handles_unequal_cluster_sizes():
    sizes = [60, 60, 12, 10]
    blocks, start = [], 0
    for g, n in enumerate(sizes):
        blocks.append(_cluster_block(g, start, n, slope=0.4, seed=g))
        start += n
    p, f, r, cl, ce = _stack(blocks)
    res = mixed_ces_inference(p, f, r, cl, ce, alternative="greater")
    assert res.n_clusters == 4
    assert res.n_cells == sum(sizes)
    assert np.isfinite(res.ces)
    assert res.re_var >= 0.0
