"""Concordance harness + config sweep vs the shipped 133 (the faithfulness proof).

The pure-metric tests run with no GO data. The sweep test consumes the shipped
``go_ids_dataframe.csv`` and the pinned obo+gaf, ranks the 8 configs, and asserts the winner
reproduces the shipped pairs well -- printing the ranked table for the record.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tessera.curate.validate import (
    ConcordanceReport,
    concordance,
    format_sweep_report,
    iter_configs,
    sweep_configs,
)

# --- pure metric tests (no GO data) -----------------------------------------------------


def test_iter_configs_dedupes_no_propagate():
    cfgs = iter_configs()
    assert len(cfgs) == 8  # 2 no-propagate + 3 relsets x 2 evidence
    no_prop = [c for c in cfgs if not c.propagate]
    assert len(no_prop) == 2  # one per evidence policy, relations collapsed
    labels = {c.label for c in cfgs}
    assert len(labels) == 8  # all labels distinct


def test_concordance_perfect_match():
    shipped = {"x": (frozenset({"IL6", "TNF"}), frozenset({"IL6R"}))}
    regen = {"x": (["IL6", "TNF"], ["IL6R"])}
    rep = concordance(regen, shipped)
    assert rep.mean_jaccard == 1.0
    assert rep.exact_pairs == 1
    assert rep.complete == 1
    assert rep.dropped_terms == []


def test_concordance_penalizes_dropped_term():
    # regeneration produced nothing for shipped term 'y' -> Jaccard 0, counted as dropped.
    shipped = {
        "x": (frozenset({"A"}), frozenset({"B"})),
        "y": (frozenset({"C"}), frozenset({"D"})),
    }
    regen = {"x": (["A"], ["B"])}
    rep = concordance(regen, shipped)
    assert rep.n_terms == 2
    assert rep.exact_pairs == 1
    assert rep.complete == 1
    assert rep.dropped_terms == ["y"]
    assert rep.mean_jaccard == pytest.approx(0.5)  # (1.0 + 0.0) / 2


def test_concordance_partial_overlap_jaccard():
    shipped = {"x": (frozenset({"A", "B"}), frozenset({"C"}))}
    regen = {"x": (["A", "B", "Z"], ["C"])}  # prod J = 2/3, resp J = 1
    rep = concordance(regen, shipped)
    t = rep.per_term[0]
    assert t.jaccard_prod == pytest.approx(2 / 3)
    assert t.jaccard_resp == 1.0
    assert t.precision_prod == pytest.approx(2 / 3)  # 2 of 3 predicted are correct
    assert t.recall_prod == 1.0  # both shipped recovered
    assert not t.exact_prod and t.exact_resp


def test_concordance_slugifies_regenerated_names():
    # regenerated table keyed by display name; shipped keyed by slug -> must align.
    shipped = {"amino_acid": (frozenset({"A"}), frozenset({"B"}))}
    regen = {"amino acid": (["A"], ["B"])}
    rep = concordance(regen, shipped)
    assert rep.exact_pairs == 1


# --- full sweep (needs pinned GO data + the shipped benchmark) ---------------------------


@pytest.fixture(scope="module")
def sweep_result(go_data_path, bench_path):
    table = pd.read_csv(f"{bench_path}/go_ids_dataframe.csv", index_col=0)
    return sweep_configs(table, bench_path, data_path=go_data_path)


def test_sweep_ranks_configs_and_prints_table(sweep_result, capsys):
    table, reports = sweep_result
    with capsys.disabled():
        print("\n" + format_sweep_report(table, reports))
    assert len(table) == 8
    # sorted descending by mean_jaccard
    assert list(table["mean_jaccard"]) == sorted(table["mean_jaccard"], reverse=True)


def test_sweep_winner_reproduces_shipped(sweep_result):
    table, reports = sweep_result
    best_row = table.iloc[0]
    best = reports[best_row["config"]]
    assert isinstance(best, ConcordanceReport)
    assert best.n_terms == 133  # measured over the full shipped set
    # Empirical finding (faithfulness proof): the shipped benchmark was built with is_a-only
    # propagation and *no* evidence-code filtering (IEA kept). This reproduces the shipped 133
    # near-perfectly and closes the 01-03 4-pair gap (zero completeness drop-outs).
    assert best_row["propagate"]
    assert best_row["relations"] == "is_a"
    assert best_row["evidence"] == "include_IEA"
    assert best.mean_jaccard >= 0.95, f"winner mean Jaccard {best.mean_jaccard:.3f} < 0.95"
    assert best.complete == 133  # every shipped pair reproduced with both sides non-empty


def test_excluding_iea_drops_pairs(sweep_result):
    # Why the 01-03 gap existed: dropping IEA annotations loses ~4 pairs to the completeness
    # rule. Including IEA recovers them -- the central question 01-04 settles.
    _, reports = sweep_result
    incl = reports["is_a / include_IEA"]
    excl = reports["is_a / exclude_IEA"]
    assert incl.complete == 133
    assert excl.complete < incl.complete
