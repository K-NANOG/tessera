import numpy as np
import pytest

from tessera import (
    AntiCausalOracle,
    CausalOracle,
    GlobalMeanBaseline,
    NeutralOracle,
    RandomOracle,
    compute_ces,
    perturbation_grid,
    run_benchmark,
    run_term,
)

PRODUCTION = ["Il6", "Tnf", "Il1b"]
RESPONSE = ["Socs3", "Nfkbia", "Cxcl10"]
LEVELS = perturbation_grid(10)


def test_perturbation_grid_is_geometric_1_to_10():
    g = perturbation_grid(10)
    assert g.shape == (10,)
    assert g[0] == pytest.approx(1.0)
    assert g[-1] == pytest.approx(10.0)
    # geometric: constant ratio between successive levels
    ratios = g[1:] / g[:-1]
    assert np.allclose(ratios, ratios[0])


def test_compute_ces_core():
    prop = np.tile(np.arange(1, 11), 3)
    fwd = prop.astype(float)  # rises with level -> rho ~ +1
    rev = np.ones_like(prop, dtype=float)  # flat -> rho 0
    assert compute_ces(prop, fwd, rev) == pytest.approx(1.0, abs=1e-9)


def test_causal_oracle_positive_ces():
    res = run_term(
        CausalOracle(sender=PRODUCTION, n_cells=100, seed=0), PRODUCTION, RESPONSE, LEVELS
    )
    assert res.ces > 0.5
    assert res.rho_forward > 0.5
    assert abs(res.rho_reverse) < 0.2
    assert res.n_cells == 100
    assert res.passes_positive_forward


def test_anticausal_oracle_negative_ces():
    res = run_term(
        AntiCausalOracle(sender=PRODUCTION, n_cells=100, seed=1), PRODUCTION, RESPONSE, LEVELS
    )
    assert res.ces < -0.5
    assert not res.passes_positive_forward


def test_random_oracle_near_zero_ces():
    res = run_term(RandomOracle(noise=0.5, n_cells=100, seed=2), PRODUCTION, RESPONSE, LEVELS)
    assert abs(res.ces) < 0.15


def test_neutral_oracle_exactly_zero():
    res = run_term(NeutralOracle(n_cells=50), PRODUCTION, RESPONSE, LEVELS)
    assert res.ces == 0.0


def test_global_mean_baseline_zero_ces():
    res = run_term(GlobalMeanBaseline(n_cells=50), PRODUCTION, RESPONSE, LEVELS)
    assert res.ces == 0.0


def test_causal_oracle_requires_sender():
    with pytest.raises(ValueError):
        CausalOracle(n_cells=10)


def test_calibrate_attaches_ci_and_p():
    res = run_term(
        CausalOracle(sender=PRODUCTION, n_cells=60, seed=0), PRODUCTION, RESPONSE, LEVELS
    )
    res.calibrate(n_perm=99, seed=0)
    assert res.ci is not None
    assert res.ci.low <= res.ci.estimate <= res.ci.high
    assert res.ci.low > 0  # a strong causal signal should exclude 0
    assert 0.0 < res.pvalue <= 1.0
    assert res.pvalue < 0.05


def test_run_benchmark_neutral_all_zero(bench_path):
    from tessera import Benchmark

    bench = Benchmark(bench_path)
    df = run_benchmark(NeutralOracle(n_cells=20), bench, calibrate=False)
    assert len(df) == 133
    assert np.allclose(df["ces"].to_numpy(), 0.0)


def test_run_benchmark_causal_positive_and_calibrated(bench_path):
    from tessera import Benchmark

    bench = Benchmark(bench_path)
    terms = bench.terms[:3]
    oracle = CausalOracle.for_benchmark(bench, n_cells=40, seed=0)
    df = run_benchmark(oracle, bench, terms=terms, calibrate=True, n_perm=99)
    assert len(df) == 3
    assert (df["ces"] > 0.5).all()
    assert df["qvalue"].notna().all()
    assert (df["ci_low"] > 0).all()
