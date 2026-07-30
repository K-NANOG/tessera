"""Recovering the animal label, and inference for the crossed animal x region design."""

from __future__ import annotations

import numpy as np
import pytest

from tessera import (
    crossed_ces_inference,
    crossing_table,
    labels_from_obs,
    mixed_ces_inference,
)

LEVELS = np.array([1.0, 2.0, 4.0, 7.0, 10.0])


NOISE = 0.6  # large enough that a cell's own CES is a noisy estimate, as it is on real tissue


def _rows(cells, *, effect, animal_shift, region_shift, rng):
    """Synthesise (prop, fwd, rev, animal, region, cell) rows with a known signal decomposition.

    Each cell contributes the same perturbation grid. The *strength* of a cell's forward
    dose-response is ``effect`` plus the shifts for its animal and region; the reverse direction
    carries no trend, so a cell's CES tracks its forward strength.

    The shifts have to modulate the strength rather than add a constant tilt: CES is built from
    Spearman correlations, so adding a per-animal offset to a monotone ramp leaves every per-cell
    rank correlation pinned at 1 and the animal effect would be invisible by construction. Noise
    at ``NOISE`` keeps each cell's CES a noisy draw, which is what gives the between-animal and
    between-region spreads something to be estimated from.
    """
    prop, fwd, rev, an, reg, cid = [], [], [], [], [], []
    for cell, animal, region in cells:
        strength = effect + animal_shift.get(animal, 0.0) + region_shift.get(region, 0.0)
        prop.extend(LEVELS)
        fwd.extend(1.0 + strength * LEVELS + rng.normal(0.0, NOISE, LEVELS.size))
        rev.extend(1.0 + rng.normal(0.0, NOISE, LEVELS.size))
        an.extend([animal] * LEVELS.size)
        reg.extend([region] * LEVELS.size)
        cid.extend([cell] * LEVELS.size)
    return (
        np.array(prop), np.array(fwd), np.array(rev),
        np.array(an, dtype=object), np.array(reg, dtype=object), np.array(cid, dtype=object),
    )


def _crossed_cells(n_animals=4, n_regions=4, per_cell=6):
    """A fully crossed design: every region sampled in every animal, as the test split is."""
    out = []
    k = 0
    for a in range(n_animals):
        for r in range(n_regions):
            for _ in range(per_cell):
                out.append((f"cell{k}", f"mouse{a}", f"region{r}"))
                k += 1
    return out


# --- label recovery -------------------------------------------------------------------------


def test_labels_from_obs_maps_barcodes_to_animals():
    obs = {"bc1": "11", "bc2": "33", "bc3": "11"}
    got = labels_from_obs(["bc1", "bc3", "bc2"], obs)
    assert list(got) == ["11", "11", "33"]


def test_labels_from_obs_refuses_to_guess_on_a_missing_barcode():
    # Silent misalignment of replicate labels would corrupt every downstream interval.
    with pytest.raises(KeyError, match="absent from the label mapping"):
        labels_from_obs(["bc1", "nope"], {"bc1": "11"})


def test_labels_from_obs_can_emit_none_when_asked():
    got = labels_from_obs(["bc1", "nope"], {"bc1": "11"}, missing="none")
    assert list(got) == ["11", None]


def test_labels_from_obs_tolerates_non_string_barcodes():
    got = labels_from_obs([np.str_("bc1")], {"bc1": "11"})
    assert list(got) == ["11"]


# --- design diagnosis -----------------------------------------------------------------------


def test_crossing_table_detects_a_crossed_design():
    cells = _crossed_cells(n_animals=3, n_regions=2, per_cell=1)
    animals = [c[1] for c in cells]
    regions = [c[2] for c in cells]
    a_levels, b_levels, counts = crossing_table(animals, regions)
    assert len(a_levels) == 3 and len(b_levels) == 2
    assert (counts > 0).all()  # crossed: no empty cell in the table


def test_crossing_table_detects_a_nested_design():
    animals = ["m0", "m0", "m1", "m1"]
    regions = ["r0", "r0", "r1", "r1"]  # each animal sees exactly one region
    _, _, counts = crossing_table(animals, regions)
    assert ((counts > 0).sum(axis=1) == 1).all()


def test_crossing_table_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length mismatch"):
        crossing_table(["a"], ["a", "b"])


# --- crossed inference ----------------------------------------------------------------------


def test_crossed_recovers_a_real_effect_and_reports_both_factor_counts():
    rng = np.random.default_rng(444)
    cells = _crossed_cells()
    prop, fwd, rev, an, reg, cid = _rows(
        cells, effect=0.30, animal_shift={}, region_shift={}, rng=rng
    )
    got = crossed_ces_inference(prop, fwd, rev, an, reg, cid)
    assert got.n_a == 4 and got.n_b == 4
    assert got.ces > 0
    assert got.low > 0  # a genuine, animal-consistent effect stays significant
    assert got.pvalue < 0.05


def test_crossed_is_not_fooled_by_a_signal_carried_by_one_animal():
    """The animal-side pseudoreplication trap, and the reason the animal label is worth recovering.

    The effect here lives entirely in one mouse: there is no population effect at all. Because the
    design is crossed, that one mouse contributes to every region, so the signal looks evenly
    spread across regions and nothing about the *spatial* grouping reveals the problem. Treating
    cells as independent is duly fooled. Fitting the animal factor exposes it: the spread is
    attributed to the animal, and the interval on the population effect widens to admit zero.
    """
    rng = np.random.default_rng(7)
    cells = _crossed_cells()
    prop, fwd, rev, an, reg, cid = _rows(
        cells, effect=0.0, animal_shift={"mouse0": 3.0}, region_shift={}, rng=rng
    )

    # the naive cell-as-replicate interval: thousands of correlated cells counted as independent
    from scipy.stats import t as _t

    import tessera.calibration as calib

    ces_vals, _ = calib._percell_ces(prop, fwd, rev, cid, an, 4)
    naive_se = float(ces_vals.std(ddof=1)) / np.sqrt(ces_vals.size)
    naive_low = float(ces_vals.mean()) - float(_t.ppf(0.975, ces_vals.size - 1)) * naive_se
    assert naive_low > 0  # the trap: cell-as-replicate calls a one-animal artefact significant

    crossed = crossed_ces_inference(prop, fwd, rev, an, reg, cid)
    assert crossed.n_a == 4 and crossed.n_b == 4
    assert crossed.low <= 0  # correctly refuses to call it significant
    assert crossed.pvalue > 0.05
    if crossed.converged:
        # and it says *where* the spread lives: between animals, not between regions
        assert crossed.var_a > crossed.var_b


def test_crossed_reports_variance_for_the_factor_that_carries_the_spread():
    rng = np.random.default_rng(11)
    cells = _crossed_cells()
    prop, fwd, rev, an, reg, cid = _rows(
        cells,
        effect=0.2,
        animal_shift={"mouse0": 0.5, "mouse3": -0.4},
        region_shift={},
        rng=rng,
    )
    got = crossed_ces_inference(prop, fwd, rev, an, reg, cid)
    if got.converged:  # variance components are only meaningful from a converged fit
        assert got.var_a > got.var_b


def test_crossed_degenerate_inputs_return_nan_not_an_exception():
    rng = np.random.default_rng(3)
    # a single animal: the crossed design collapses, so there is nothing to estimate
    cells = [(f"cell{k}", "mouse0", "region0") for k in range(4)]
    prop, fwd, rev, an, reg, cid = _rows(
        cells, effect=0.3, animal_shift={}, region_shift={}, rng=rng
    )
    got = crossed_ces_inference(prop, fwd, rev, an, reg, cid)
    assert np.isnan(got.ces)
    assert got.converged is False


def test_crossed_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length mismatch"):
        crossed_ces_inference(
            np.ones(4), np.ones(4), np.ones(4),
            np.array(["a"] * 4, dtype=object),
            np.array(["b"] * 3, dtype=object),
            np.array(["c"] * 4, dtype=object),
        )


@pytest.mark.parametrize("seed", [0, 5, 13, 21, 34, 55])
def test_crossed_is_symmetric_where_it_converges(seed):
    """Symmetry is conditional on convergence, and the test says so.

    An earlier version of this test asserted `ab.converged == ba.converged` and passed only because
    its single seed happened to converge both ways. That is false of the estimator: the likelihood
    and the optimiser start are symmetric, so a differing convergence flag is floating-point path
    noise, and on the real benchmark two interactions decide one way and abstain the other. A green
    test certifying an invariant the code does not have is worse than no test, so the guarantee is
    now stated as it actually holds, and checked across several seeds rather than one.

    Where BOTH orderings converge the agreement must be exact to floating point, with the variance
    components exchanging places. Where they disagree, the abstaining side must publish nothing
    significance-shaped.
    """
    rng = np.random.default_rng(seed)
    cells = _crossed_cells(per_cell=8)
    prop, fwd, rev, an, reg, cid = _rows(
        cells, effect=0.35, animal_shift={"mouse2": 0.3}, region_shift={"region1": 0.2}, rng=rng
    )
    ab = crossed_ces_inference(prop, fwd, rev, an, reg, cid)
    ba = crossed_ces_inference(prop, fwd, rev, reg, an, cid)

    # the point estimate is fit-independent and must agree either way
    assert ab.ces == pytest.approx(ba.ces, abs=1e-6)

    if ab.converged and ba.converged:
        # exact to optimiser noise, not to the last bit: the two orderings traverse the same
        # likelihood by different floating-point paths
        assert ab.low == pytest.approx(ba.low, abs=1e-6)
        assert ab.high == pytest.approx(ba.high, abs=1e-6)
        assert ab.pvalue == pytest.approx(ba.pvalue, abs=1e-6)
        assert ab.var_a == pytest.approx(ba.var_b, abs=1e-6)  # the components swap
        assert ab.var_b == pytest.approx(ba.var_a, abs=1e-6)
    for side in (ab, ba):
        if not side.converged:
            assert np.isnan(side.pvalue)
            assert np.isnan(side.low) and np.isnan(side.high)
            assert np.isnan(side.var_a) and np.isnan(side.var_b)


def test_abstained_fit_publishes_no_interval():
    """Regression: withholding the p-value while publishing an interval is not abstention.

    On the real benchmark 6 of 10 abstained interactions carried an interval EXCLUDING zero, in the
    same columns as trustworthy fits, so reading the interval rather than the q-value gave 8
    survivors instead of 2. An unfittable model has no honest interval to offer.
    """
    import tessera.calibration as calib

    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __import__

    def _no_mixedlm(name, *args, **kwargs):
        if name == "statsmodels.regression.mixed_linear_model":
            raise ImportError("forced")
        return real_import(name, *args, **kwargs)

    rng = np.random.default_rng(3)
    cells = _crossed_cells(per_cell=8)
    prop, fwd, rev, an, reg, cid = _rows(
        cells, effect=0.9, animal_shift={}, region_shift={}, rng=rng
    )
    import builtins

    orig = builtins.__import__
    builtins.__import__ = _no_mixedlm
    try:
        got = calib.crossed_ces_inference(prop, fwd, rev, an, reg, cid)
    finally:
        builtins.__import__ = orig

    assert got.converged is False
    assert np.isfinite(got.ces)  # the point estimate is still descriptive
    assert np.isnan(got.low) and np.isnan(got.high)
    assert np.isnan(got.pvalue)


def test_crossed_applies_the_same_level_floor_as_the_one_way_estimator():
    """Regression: the crossed arm silently kept levels the one-way arm had refused.

    On the real benchmark this made 5 interactions non-comparable between the two arms, including
    one where `cluster_ces_inference` returned n_clusters=0 while the crossed model still built a
    3x3 fit. Counts from two arms scored over different level sets cannot be compared.
    """
    rng = np.random.default_rng(8)
    cells = _crossed_cells(per_cell=8)
    # one region represented by a single cell: far below any sensible floor
    cells = [c for c in cells if c[2] != "region3"] + [("cellX", "mouse0", "region3")]
    prop, fwd, rev, an, reg, cid = _rows(
        cells, effect=0.4, animal_shift={}, region_shift={}, rng=rng
    )
    loose = crossed_ces_inference(prop, fwd, rev, an, reg, cid, min_cells_per_level=1)
    floored = crossed_ces_inference(prop, fwd, rev, an, reg, cid, min_cells_per_level=5)
    assert loose.n_b == 4
    assert floored.n_b == 3  # the single-cell region is dropped, as the one-way estimator drops it
    assert floored.n_cells < loose.n_cells


def test_converged_fit_reports_variance_components_and_a_finite_interval():
    rng = np.random.default_rng(5)
    cells = _crossed_cells(per_cell=10)
    prop, fwd, rev, an, reg, cid = _rows(
        cells,
        effect=0.4,
        animal_shift={"mouse0": 0.5, "mouse3": -0.3},
        region_shift={},
        rng=rng,
    )
    got = crossed_ces_inference(prop, fwd, rev, an, reg, cid)
    if got.converged:
        assert np.isfinite(got.var_a) and np.isfinite(got.var_b)
        assert got.high > got.low
        assert got.n_cells == len(cells)


# --- reachable from the benchmark sweep -----------------------------------------------------


def _two_factor_bench(n_cells):
    """An oracle plus a two-term bench, with crossed animal and region labels over its cells."""
    from tessera.oracles import CausalOracle

    sender, response = ["G1", "G2"], ["R1", "R2"]
    oracle = CausalOracle(sender=sender, effect=0.6, noise=0.02, n_cells=n_cells, seed=1)

    class _Bench:
        terms = ["t1", "t2"]

        def pairs(self, _t):
            return sender, response

    animals = np.array([f"m{i % 4}" for i in range(n_cells)], dtype=object)
    regions = np.array([f"r{(i // 4) % 4}" for i in range(n_cells)], dtype=object)
    return oracle, _Bench(), animals, regions


def test_sweep_emits_crossed_columns_when_a_second_factor_is_given():
    from tessera.ces import run_benchmark_clustered
    from tessera.perturb import perturbation_grid

    oracle, bench, animals, regions = _two_factor_bench(160)
    df = run_benchmark_clustered(
        oracle, bench, regions, levels=perturbation_grid(10),
        min_cells_per_cluster=20, calibrate_naive=False, center_clusters_b=animals,
    )
    for col in ("crossed_ces", "crossed_ci_low", "crossed_ci_high", "crossed_pvalue",
                "crossed_qvalue", "crossed_n_a", "crossed_n_b", "crossed_var_a",
                "crossed_var_b", "crossed_converged"):
        assert col in df.columns
    assert (df["crossed_n_a"] == 4).all() and (df["crossed_n_b"] == 4).all()
    # A q-value exists exactly where the fit converged: an unconverged fit abstains, so its
    # p-value is NaN and bh_fdr passes that through rather than adjusting a number it should not
    # have been given. The interval is still reported either way.
    conv = df["crossed_converged"].astype(bool)
    assert df.loc[~conv, "crossed_pvalue"].isna().all()
    assert df.loc[~conv, "crossed_qvalue"].isna().all()
    assert df.loc[conv, "crossed_qvalue"].notna().all()
    # An abstained fit publishes no interval either: an interval is significance-shaped, and one
    # excluding zero next to a NaN q-value is exactly how an abstention gets read as a result.
    assert df.loc[~conv, "crossed_ci_low"].isna().all()
    assert df.loc[~conv, "crossed_ci_high"].isna().all()
    assert df.loc[conv, "crossed_ci_low"].notna().all()


def test_sweep_omits_crossed_columns_without_a_second_factor():
    from tessera.ces import run_benchmark_clustered
    from tessera.perturb import perturbation_grid

    oracle, bench, _, regions = _two_factor_bench(160)
    df = run_benchmark_clustered(
        oracle, bench, regions, levels=perturbation_grid(10),
        min_cells_per_cluster=20, calibrate_naive=False,
    )
    assert "cluster_ces" in df.columns  # the one-way analysis is unaffected
    assert not [c for c in df.columns if c.startswith("crossed_")]


def test_sweep_adjusts_crossed_qvalues_across_terms():
    """The crossed p-values form their own BH family, adjusted over the same interactions."""
    from tessera.calibration import bh_fdr
    from tessera.ces import run_benchmark_clustered
    from tessera.perturb import perturbation_grid

    oracle, bench, animals, regions = _two_factor_bench(160)
    df = run_benchmark_clustered(
        oracle, bench, regions, levels=perturbation_grid(10),
        min_cells_per_cluster=20, calibrate_naive=False, center_clusters_b=animals,
    )
    expected = bh_fdr(df["crossed_pvalue"].to_numpy())
    np.testing.assert_allclose(df["crossed_qvalue"].to_numpy(), expected, rtol=1e-12)
    # and it is a *separate* family from the one-way q-values
    assert not np.allclose(df["crossed_qvalue"], df["cluster_qvalue"])


def test_second_factor_without_a_cell_label_raises():
    """The crossed estimator models the per-cell CES, so a missing cell label is a caller error."""
    from tessera.ces import ces_from_arrays_clustered

    n = 40
    prop = np.tile(LEVELS, n // LEVELS.size)
    with pytest.raises(ValueError, match="needs a per-row `cell` label"):
        ces_from_arrays_clustered(
            prop, np.ones(n), np.ones(n),
            np.array(["r0"] * n, dtype=object),
            cell=None,
            cluster_b=np.array(["m0"] * n, dtype=object),
        )


def test_sweep_gates_both_factors_with_the_same_validity_mask():
    """Row-order drift between the two factors is the failure that would corrupt every interval."""
    from tessera.ces import run_term_clustered
    from tessera.perturb import perturbation_grid

    oracle, bench, animals, regions = _two_factor_bench(160)
    production, response = bench.pairs("t1")
    res = run_term_clustered(
        oracle, production, response, perturbation_grid(10), regions,
        term="t1", min_cells_per_cluster=20, calibrate_naive=False,
        center_clusters_b=animals,
    )
    assert res.crossed_ci is not None
    assert res.crossed_ci.n_a == 4 and res.crossed_ci.n_b == 4
    assert res.crossed_ci.n_cells == res.n_cells


def test_run_term_clustered_rejects_a_misaligned_second_factor():
    from tessera.ces import run_term_clustered
    from tessera.perturb import perturbation_grid

    oracle, bench, _, regions = _two_factor_bench(160)
    production, response = bench.pairs("t1")
    with pytest.raises(ValueError, match="center_clusters_b length"):
        run_term_clustered(
            oracle, production, response, perturbation_grid(10), regions,
            term="t1", center_clusters_b=np.array(["m0"] * 7, dtype=object),
        )


def test_degenerate_mixed_fit_is_caught_rather_than_reported_as_converged():
    """Regression: a boundary fit once returned plus-or-minus 1.4e7 with converged=True.

    CES is bounded on [-2, 2], so a standard error larger than the spread of the per-cell values
    is a diverged fit however the optimiser reports itself, and the conservative between-cluster
    interval must be used instead.
    """
    rng = np.random.default_rng(7)
    cells = _crossed_cells()
    prop, fwd, rev, an, reg, cid = _rows(
        cells, effect=0.0, animal_shift={"mouse0": 3.0}, region_shift={}, rng=rng
    )
    got = mixed_ces_inference(prop, fwd, rev, reg, cid)
    assert got.converged is False
    assert np.isfinite(got.low) and np.isfinite(got.high)
    assert got.high - got.low < 4.0  # the whole range CES can occupy
