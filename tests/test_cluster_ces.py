"""Tests for spatially-valid (cluster-robust) CES inference.

The load-bearing test is the pseudoreplication trap: a CES signal carried by ONE cluster
(animal) looks strongly significant to the naive cell-as-unit test, but the cluster-robust
inference correctly refuses to call it significant, because the between-cluster spread is huge.
All torch-free.
"""

from __future__ import annotations

import numpy as np

from tessera.calibration import cluster_ces_inference
from tessera.ces import ces_from_arrays, ces_from_arrays_clustered


def _levels(n_levels=10):
    return np.power(10.0, np.linspace(0, 1, n_levels))


def _cluster_block(cluster_id, n_cells, slope, n_levels=10, seed=0):
    """One cluster's rows: forward rises with `slope`, reverse flat. -> prop/fwd/rev/cluster."""
    rng = np.random.default_rng(seed)
    levels = _levels(n_levels)
    prop = np.repeat(levels, n_cells)
    fwd = 1.0 + slope * (prop - 1.0) + rng.normal(0, 0.01, prop.size)
    rev = 1.0 + rng.normal(0, 0.01, prop.size)
    cl = np.array([cluster_id] * prop.size, dtype=object)
    return prop, fwd, rev, cl


def _stack(blocks):
    p = np.concatenate([b[0] for b in blocks])
    f = np.concatenate([b[1] for b in blocks])
    r = np.concatenate([b[2] for b in blocks])
    c = np.concatenate([b[3] for b in blocks])
    return p, f, r, c


def test_all_clusters_agree_is_significant():
    # 4 animals, each with the same strong causal signal -> cluster CI excludes 0, p small.
    blocks = [_cluster_block(f"m{i}", 300, slope=0.5, seed=i) for i in range(4)]
    prop, fwd, rev, cl = _stack(blocks)
    cc = cluster_ces_inference(prop, fwd, rev, cl, min_cells_per_cluster=20)
    assert cc.n_clusters == 4
    assert cc.low > 0  # interval excludes zero
    assert cc.pvalue < 0.05
    assert cc.naive_cells == 1200  # 4 x 300


def test_pseudoreplication_trap_caught():
    # One animal carries a huge signal; three are flat. Pooled (naive) CES looks strongly
    # positive and the naive permutation-style point estimate is large, but cluster inference
    # sees one big value and three near-zero -> wide spread -> NOT significant.
    blocks = [
        _cluster_block("m0", 1000, slope=0.9, seed=0),  # the one loud animal
        _cluster_block("m1", 300, slope=0.0, seed=1),
        _cluster_block("m2", 300, slope=0.0, seed=2),
        _cluster_block("m3", 300, slope=0.0, seed=3),
    ]
    prop, fwd, rev, cl = _stack(blocks)

    naive = ces_from_arrays(prop, fwd, rev)
    assert naive.ces > 0.2  # naive is fooled: pooled CES looks clearly positive

    cc = cluster_ces_inference(prop, fwd, rev, cl, min_cells_per_cluster=20)
    assert cc.n_clusters == 4
    assert cc.low < 0 < cc.high  # cluster interval includes zero
    assert cc.pvalue > 0.05  # correctly NOT significant
    # the per-cluster spread is the tell: one big, three ~0
    per = np.array(cc.per_cluster)
    assert per.max() > 0.5 and abs(np.sort(per)[1]) < 0.2


def test_naive_vs_cluster_reported_together():
    blocks = [_cluster_block(f"m{i}", 300, slope=0.5, seed=i) for i in range(4)]
    prop, fwd, rev, cl = _stack(blocks)
    res = ces_from_arrays_clustered(prop, fwd, rev, cl, term="t", min_cells_per_cluster=20)
    assert res.term == "t"
    assert np.isclose(res.ces, ces_from_arrays(prop, fwd, rev).ces)  # pooled estimate unchanged
    assert res.cluster_ci is not None
    assert res.cluster_ci.n_clusters == 4
    # the honest effective n (4 animals) is vastly smaller than the naive cell count
    assert res.cluster_ci.n_clusters < res.cluster_ci.naive_cells


def test_too_few_clusters_is_underpowered_not_significant():
    # a single animal cannot support between-cluster inference -> NaN, never a false positive.
    prop, fwd, rev, cl = _cluster_block("solo", 400, slope=0.6)
    cc = cluster_ces_inference(prop, fwd, rev, cl, min_cells_per_cluster=20)
    assert cc.n_clusters == 1
    assert np.isnan(cc.low) and np.isnan(cc.pvalue)


def test_run_term_clustered_with_oracle():
    # End-to-end via a PerturbationModel: a causal oracle + per-cell cluster labels → the result
    # carries both the naive interval and the cluster-robust ClusterCI.
    from tessera.ces import run_term_clustered
    from tessera.oracles import CausalOracle
    from tessera.perturb import perturbation_grid

    sender, response = ["G1", "G2", "G3"], ["R1", "R2", "R3"]
    oracle = CausalOracle(sender=sender, effect=0.6, noise=0.02, n_cells=200, seed=0)
    clusters = np.array(["m1"] * 100 + ["m2"] * 100, dtype=object)  # 2 animals, 100 cells each
    res = run_term_clustered(oracle, sender, response, perturbation_grid(10), clusters,
                             term="t", min_cells_per_cluster=20, calibrate_naive=True)
    assert res.cluster_ci is not None
    assert res.cluster_ci.n_clusters == 2
    assert res.ces > 0.5  # the causal signal is real and present in both animals
    assert res.cluster_ci.low > 0  # and it survives cluster-robust inference (both agree)
    assert res.pvalue is not None  # naive interval reported alongside


def test_run_term_clustered_carries_mixed_ci():
    # The clustered driver now also attaches the NEBULA-class mixed-effects estimate, which should
    # agree with the cluster-robust one when the causal signal is present in all animals.
    from tessera.ces import run_term_clustered
    from tessera.oracles import CausalOracle
    from tessera.perturb import perturbation_grid

    sender, response = ["G1", "G2", "G3"], ["R1", "R2", "R3"]
    oracle = CausalOracle(sender=sender, effect=0.6, noise=0.02, n_cells=200, seed=0)
    clusters = np.array(["m1"] * 100 + ["m2"] * 100, dtype=object)
    res = run_term_clustered(oracle, sender, response, perturbation_grid(10), clusters,
                             term="t", min_cells_per_cluster=20)
    assert res.mixed_ci is not None
    assert res.mixed_ci.n_clusters == 2
    assert res.mixed_ci.n_cells == 200
    # both replicate-aware methods agree on the sign and significance (convergent validation)
    assert res.mixed_ci.low > 0
    assert (res.cluster_ci.low > 0) == (res.mixed_ci.low > 0)


def test_run_benchmark_clustered_dataframe_has_mixed_columns():
    from tessera.ces import run_benchmark_clustered
    from tessera.oracles import CausalOracle
    from tessera.perturb import perturbation_grid

    sender, response = ["G1", "G2"], ["R1", "R2"]
    oracle = CausalOracle(sender=sender, effect=0.6, noise=0.02, n_cells=120, seed=1)

    class _Bench:
        terms = ["t"]

        def pairs(self, _t):
            return sender, response

    clusters = np.array(["m1"] * 60 + ["m2"] * 60, dtype=object)
    df = run_benchmark_clustered(oracle, _Bench(), clusters, levels=perturbation_grid(10),
                                 min_cells_per_cluster=20, calibrate_naive=False)
    for col in ("mixed_ces", "mixed_ci_low", "mixed_pvalue", "mixed_qvalue", "mixed_converged"):
        assert col in df.columns
    assert df["mixed_qvalue"].notna().any()


def test_underpowered_clusters_dropped():
    # tiny clusters below the floor are excluded, not silently trusted.
    blocks = [
        _cluster_block("big1", 300, slope=0.5, seed=0),
        _cluster_block("big2", 300, slope=0.5, seed=1),
        _cluster_block("tiny", 3, slope=0.5, seed=2),  # below min_cells_per_cluster=20
    ]
    prop, fwd, rev, cl = _stack(blocks)
    cc = cluster_ces_inference(prop, fwd, rev, cl, min_cells_per_cluster=20)
    assert cc.n_clusters == 2  # tiny dropped
