"""Tests for receiver-cell-type-resolved CES (``celltype_ces`` + Route-A ``by_celltype``).

All torch-free: they exercise the pure aggregation over already-flattened rows, which is the
whole point of the cell-type-resolved path, no model re-run, no GPU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tessera.adapters.spatialprop_results import score_results_dir
from tessera.aggregate import celltype_leaderboard
from tessera.ces import celltype_ces, ces_from_arrays, run_term_celltype
from tessera.oracles import CelltypeLocalizedOracle, NeutralOracle, RandomOracle
from tessera.perturb import perturbation_grid


def _levels(n_levels=10):
    return np.power(10.0, np.linspace(0, 1, n_levels))


def _causal(prop, slope=0.5, seed=0):
    rng = np.random.default_rng(seed)
    fwd = 1.0 + slope * (prop - 1.0) + rng.normal(0, 0.01, prop.size)
    rev = 1.0 + rng.normal(0, 0.01, prop.size)
    return fwd, rev


def _flat(prop, seed=1):
    rng = np.random.default_rng(seed)
    fwd = 1.0 + rng.normal(0, 0.01, prop.size)
    rev = 1.0 + rng.normal(0, 0.01, prop.size)
    return fwd, rev


def _two_celltypes(n_a=60, n_b=60, n_levels=10):
    """Cell type A carries the causal signal; B is flat (CES ~ 0)."""
    levels = _levels(n_levels)
    pa = np.repeat(levels, n_a)
    fa, ra = _causal(pa)
    ca = np.array(["A"] * pa.size, dtype=object)
    pb = np.repeat(levels, n_b)
    fb, rb = _flat(pb)
    cb = np.array(["B"] * pb.size, dtype=object)
    prop = np.concatenate([pa, pb])
    fwd = np.concatenate([fa, fb])
    rev = np.concatenate([ra, rb])
    ct = np.concatenate([ca, cb])
    return prop, fwd, rev, ct


def test_single_celltype_reduces_to_pooled():
    levels = _levels()
    prop = np.repeat(levels, 60)
    fwd, rev = _causal(prop)
    ct = np.array(["only"] * prop.size, dtype=object)
    groups = celltype_ces(prop, fwd, rev, ct, term="t", min_cells=10)
    assert len(groups) == 1
    pooled = ces_from_arrays(prop, fwd, rev, term="t")
    assert np.isclose(groups[0].ces, pooled.ces)
    assert groups[0].celltype == "only"
    assert groups[0].n_cells == 60


def test_localized_signal_recovered_in_right_celltype():
    prop, fwd, rev, ct = _two_celltypes()
    groups = {g.celltype: g for g in celltype_ces(prop, fwd, rev, ct, min_cells=50)}
    assert groups["A"].ces > 0.5  # causal type
    assert abs(groups["B"].ces) < 0.2  # flat type
    pooled = ces_from_arrays(prop, fwd, rev).ces
    assert groups["B"].ces < pooled < groups["A"].ces  # pooled sits between


def test_min_cells_floor_flags_underpowered_not_dropped():
    # A above floor (60 cells); B below (5 cells) -> B flagged NaN, still present.
    prop, fwd, rev, ct = _two_celltypes(n_a=60, n_b=5)
    groups = {g.celltype: g for g in celltype_ces(prop, fwd, rev, ct, min_cells=50)}
    assert set(groups) == {"A", "B"}  # nothing dropped
    assert np.isfinite(groups["A"].ces)
    assert np.isnan(groups["B"].ces)
    assert groups["B"].n_cells == 5  # real count recorded
    assert groups["B"].passes_positive_forward is False  # NaN rho_forward > 0 -> False


def test_results_ordered_by_cell_count():
    prop, fwd, rev, ct = _two_celltypes(n_a=80, n_b=40)
    groups = celltype_ces(prop, fwd, rev, ct, min_cells=10)
    assert [g.n_cells for g in groups] == sorted([g.n_cells for g in groups], reverse=True)


def test_length_mismatch_raises():
    prop = np.arange(10.0)
    try:
        celltype_ces(prop, prop, prop, np.array(["x"] * 9, dtype=object))
    except ValueError as e:
        assert "length mismatch" in str(e)
    else:
        raise AssertionError("expected ValueError on length mismatch")


def test_route_a_by_celltype_localizes_signal(tmp_path):
    prop, fwd, rev, ct = _two_celltypes()
    term = "cytokine"
    tdir = tmp_path / term
    tdir.mkdir()
    savename = "multiplier_10steps_model"
    pd.DataFrame(
        {"Prop": prop, "Normalized Forward": fwd, "Normalized Reverse": rev, "Celltype": ct}
    ).to_csv(tdir / f"{savename}_results.csv", index=False)

    df = score_results_dir(tmp_path, savename, by_celltype=True, calibrate=False, min_cells=50)
    assert set(df["celltype"]) == {"A", "B"}
    assert (df["term"] == term).all()
    a = df[df["celltype"] == "A"].iloc[0]["ces"]
    b = df[df["celltype"] == "B"].iloc[0]["ces"]
    assert a > 0.5 and abs(b) < 0.2

    # pooled (default) sits between the two celltype scores
    pooled = score_results_dir(tmp_path, savename, calibrate=False).iloc[0]["ces"]
    assert b < pooled < a


# --- Task 2: celltype-localized synthetic oracle (data-free ground truth) ---


def _sender():
    return ["GENE1", "GENE2", "GENE3"]


def _response():
    return ["RECV1", "RECV2", "RECV3"]


def test_localized_oracle_recovered_in_target_celltype_only():
    oracle = CelltypeLocalizedOracle(
        target_celltype="B", celltype_names=("A", "B", "C"), n_cells_per_type=80,
        sender=_sender(), effect=1.0, noise=0.02, seed=0,
    )
    levels = perturbation_grid(10)
    groups = {
        g.celltype: g
        for g in run_term_celltype(
            oracle, _sender(), _response(), levels, oracle.celltypes, min_cells=50,
        )
    }
    assert set(groups) == {"A", "B", "C"}
    assert groups["B"].ces > 0.5  # signal localized here
    assert abs(groups["A"].ces) < 0.2 and abs(groups["C"].ces) < 0.2  # flat elsewhere


def test_random_and_neutral_oracles_flat_in_every_celltype():
    levels = perturbation_grid(10)
    labels = np.array(["A"] * 100 + ["B"] * 100, dtype=object)
    for oracle in (RandomOracle(noise=0.5, n_cells=200, seed=0), NeutralOracle(n_cells=200)):
        groups = run_term_celltype(oracle, _sender(), _response(), levels, labels, min_cells=50)
        for g in groups:
            assert abs(g.ces) < 0.2, (type(oracle).__name__, g.celltype, g.ces)


# --- Task 1: leaderboard + per-celltype selection-aware summary ---


def _toy_frame():
    # term t1: A strongly causal, B weak; term t2: A weak, B causal; C under-powered (NaN)
    return pd.DataFrame(
        [
            {"term": "t1", "celltype": "A", "ces": 0.40, "passes_positive_forward": True,
             "n_cells": 120},
            {"term": "t1", "celltype": "B", "ces": 0.05, "passes_positive_forward": True,
             "n_cells": 90},
            {"term": "t1", "celltype": "C", "ces": np.nan, "passes_positive_forward": False,
             "n_cells": 12},
            {"term": "t2", "celltype": "A", "ces": 0.02, "passes_positive_forward": True,
             "n_cells": 110},
            {"term": "t2", "celltype": "B", "ces": 0.33, "passes_positive_forward": True,
             "n_cells": 80},
            {"term": "t2", "celltype": "C", "ces": -0.10, "passes_positive_forward": False,
             "n_cells": 70},
        ]
    )


def test_leaderboard_rankings_and_underpowered_handling():
    lb = celltype_leaderboard(_toy_frame())

    # per-interaction: celltypes ranked by CES (NaN last)
    t1 = lb.by_interaction["t1"]
    assert list(t1["celltype"]) == ["A", "B", "C"]
    assert bool(t1.iloc[-1]["underpowered"]) is True  # the NaN-CES C row sinks last, flagged

    # per-celltype: interactions ranked by CES
    a = lb.by_celltype["A"]
    assert list(a["term"]) == ["t1", "t2"]  # 0.40 > 0.02

    # under-powered cell excluded from means but counted
    summ = lb.celltype_summary.set_index("celltype")
    assert summ.loc["C", "n_underpowered"] == 1
    assert summ.loc["C", "n_interactions"] == 2
    # C's only powered, positive-forward row count = 0 (the -0.10 row fails the filter)
    assert summ.loc["C", "n_positive_forward"] == 0
    # A mean over its two finite CES (0.40, 0.02) = 0.21
    assert np.isclose(summ.loc["A", "mean_ces_all"], 0.21)
    assert np.isclose(summ.loc["A", "mean_ces_positive_forward"], 0.21)


def test_leaderboard_top_truncates():
    lb = celltype_leaderboard(_toy_frame(), top=1)
    assert all(len(v) == 1 for v in lb.by_interaction.values())
    assert all(len(v) == 1 for v in lb.by_celltype.values())


def test_leaderboard_empty_frame():
    lb = celltype_leaderboard(pd.DataFrame())
    assert lb.by_interaction == {} and lb.by_celltype == {}
    assert lb.celltype_summary.empty
