"""Tests for ``ces_from_arrays`` and the Route-A results reader (both torch-free)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tessera.adapters.spatialprop_results import read_results_csv, score_results_dir
from tessera.ces import ces_from_arrays


def _synthetic(n_levels=10, n_cells=40, slope=0.5, seed=0):
    """Forward response rising with level (causal), reverse flat — a clean positive-CES case."""
    rng = np.random.default_rng(seed)
    levels = np.power(10.0, np.linspace(0, 1, n_levels))
    prop = np.repeat(levels, n_cells)
    fwd = 1.0 + slope * (prop - 1.0) + rng.normal(0, 0.01, prop.size)
    rev = 1.0 + rng.normal(0, 0.01, prop.size)
    return prop, fwd, rev


def test_ces_positive_when_forward_tracks_level():
    prop, fwd, rev = _synthetic()
    res = ces_from_arrays(prop, fwd, rev, term="t")
    assert res.ces > 0.5
    assert res.rho_forward > 0.9
    assert abs(res.rho_reverse) < 0.2
    assert res.n_cells == 40


def test_ces_sign_flips_on_swap():
    prop, fwd, rev = _synthetic()
    base = ces_from_arrays(prop, fwd, rev)
    swapped = ces_from_arrays(prop, rev, fwd)
    assert np.sign(swapped.ces) == -np.sign(base.ces)


def test_non_finite_rows_dropped():
    prop, fwd, rev = _synthetic(n_levels=4, n_cells=5)
    fwd = fwd.copy()
    fwd[0] = np.inf
    rev = rev.copy()
    rev[1] = np.nan
    res = ces_from_arrays(prop, fwd, rev)
    assert res.n_points == prop.size - 2  # two non-finite rows removed
    assert np.isfinite(res.ces)


def test_empty_returns_zero():
    res = ces_from_arrays(np.empty(0), np.empty(0), np.empty(0))
    assert res.ces == 0.0
    assert res.n_points == 0


def test_score_results_dir_matches_ces_from_arrays(tmp_path):
    prop, fwd, rev = _synthetic(seed=1)
    term = "cytokine"
    tdir = tmp_path / term
    tdir.mkdir()
    savename = "multiplier_10steps_model"
    pd.DataFrame(
        {"Prop": prop, "Normalized Forward": fwd, "Normalized Reverse": rev,
         "Celltype": ["X"] * prop.size}
    ).to_csv(tdir / f"{savename}_results.csv", index=False)

    # reader round-trips the arrays
    p2, f2, r2 = read_results_csv(tdir / f"{savename}_results.csv")
    assert np.allclose(p2, prop) and np.allclose(f2, fwd) and np.allclose(r2, rev)

    df = score_results_dir(tmp_path, savename, calibrate=False)
    assert len(df) == 1
    assert df.iloc[0]["term"] == term
    expected = ces_from_arrays(prop, fwd, rev, term=term)
    assert np.isclose(df.iloc[0]["ces"], expected.ces)
