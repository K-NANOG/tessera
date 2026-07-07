"""Property-based + boundary tests for the concordance metrics and curation helpers.

The concordance numbers ARE the faithfulness claim ("mean Jaccard 0.976"), so the metric must
be mathematically sound, not just plausible on a couple of examples. These tests pin its
algebraic contracts with Hypothesis (driven through the *public* ``concordance`` API on
synthetic gene sets -- behavior, not internals) and lock the empty-set boundaries of the metric
helpers directly. Two pure curation helpers (``term_slug`` injectivity, ``_cell_to_ids``
coercion) get their edge cases here too.
"""

from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tessera.curate.build import _cell_to_ids, normalize_go_id_table, term_slug
from tessera.curate.validate import (
    ConcordanceReport,
    _jaccard,
    _precision,
    _recall,
    concordance,
)

# Gene-symbol-shaped tokens: short upper-case strings.
genes = st.sets(st.text(alphabet="ABCDEFG", min_size=1, max_size=3), max_size=8)


def _one_term(regen_sets, shipped_sets):
    """Run concordance on a single synthetic term and return its TermConcordance."""
    rp, rr = regen_sets
    sp, sr = shipped_sets
    rep = concordance({"x": (sorted(rp), sorted(rr))}, {"x": (frozenset(sp), frozenset(sr))})
    return rep.per_term[0]


# --- metric algebra via the public concordance API --------------------------------------


@given(rp=genes, rr=genes, sp=genes, sr=genes)
def test_metrics_are_bounded_unit_interval(rp, rr, sp, sr):
    t = _one_term((rp, rr), (sp, sr))
    for v in (
        t.jaccard_prod, t.jaccard_resp,
        t.precision_prod, t.precision_resp,
        t.recall_prod, t.recall_resp,
    ):
        assert 0.0 <= v <= 1.0


@given(a=genes, b=genes)
def test_jaccard_is_symmetric(a, b):
    # concordance(regen, shipped) and its role-swap must give the same Jaccard.
    forward = _one_term((a, set()), (b, set())).jaccard_prod
    backward = _one_term((b, set()), (a, set())).jaccard_prod
    assert forward == pytest.approx(backward)


@given(s=genes)
def test_identical_sets_are_exact_with_jaccard_one(s):
    t = _one_term((s, s), (s, s))
    assert t.exact_prod and t.exact_resp
    assert t.jaccard_prod == 1.0 and t.jaccard_resp == 1.0
    assert t.precision_prod == 1.0 and t.recall_prod == 1.0


@given(rp=genes, rr=genes, sp=genes, sr=genes)
def test_exact_match_iff_jaccard_one(rp, rr, sp, sr):
    t = _one_term((rp, rr), (sp, sr))
    assert t.exact_prod == (t.jaccard_prod == 1.0)
    assert t.exact_resp == (t.jaccard_resp == 1.0)


@given(shipped=genes.filter(bool), extra=genes)
def test_superset_regeneration_has_full_recall(shipped, extra):
    # The 01-04 residual pattern: when regen ⊇ a non-empty shipped set, recall is 1.0 (we lose
    # nothing); precision may dip from the extras. This is the honesty claim made in the README.
    # (Empty shipped is excluded: recall over an empty truth is the separate boundary contract
    # locked in test_precision_recall_empty_boundaries.)
    regen = shipped | extra
    t = _one_term((regen, set()), (shipped, set()))
    assert t.recall_prod == 1.0
    if extra - shipped:
        assert t.precision_prod < 1.0


@given(sp=genes.filter(bool), sr=genes.filter(bool))
def test_dropped_term_is_penalized_to_zero_jaccard(sp, sr):
    # A shipped term the regeneration omits entirely -> empty regen sets -> Jaccard 0, counted
    # as a completeness drop-out (not silently excluded).
    rep = concordance({}, {"x": (frozenset(sp), frozenset(sr))})
    t = rep.per_term[0]
    assert t.jaccard_prod == 0.0 and t.jaccard_resp == 0.0
    assert not t.regenerated_complete
    assert rep.dropped_terms == ["x"]


# --- metric helper boundaries (the empty-set design choices) ----------------------------


def test_jaccard_of_two_empty_sets_is_one():
    # Two empty sides "agree" -> Jaccard 1.0 (a both-empty term is not a discordance).
    assert _jaccard(frozenset(), frozenset()) == 1.0


def test_precision_recall_empty_boundaries():
    empty, x = frozenset(), frozenset({"A"})
    assert _precision(empty, empty) == 1.0  # nothing predicted, nothing to be wrong about
    assert _precision(empty, x) == 0.0  # predicted nothing but truth non-empty
    assert _recall(x, empty) == 0.0  # nothing to recall, but something predicted
    assert _recall(empty, x) == 0.0  # missed the one truth gene
    assert _precision(x, x) == 1.0 and _recall(x, x) == 1.0


# --- term_slug injectivity + filename round-trip over the real mediator set --------------


def test_slug_is_injective_over_shipped_mediators(bench_path):
    # VERIFY I9: slugs must not collide, else two mediators overwrite each other's pair files.
    names = pd.read_csv(f"{bench_path}/go_ids_dataframe.csv", index_col=0).index
    slugs = [term_slug(n) for n in names]
    assert len(set(slugs)) == len(slugs), "term_slug collision across shipped mediator names"


def test_every_shipped_pair_slug_maps_back_to_a_mediator(bench_path):
    from pathlib import Path

    name_slugs = {
        term_slug(n)
        for n in pd.read_csv(f"{bench_path}/go_ids_dataframe.csv", index_col=0).index
    }
    pair_slugs = {
        p.name[len("production_"):-len(".csv")]
        for p in (Path(bench_path) / "pairs").glob("production_*.csv")
    }
    assert pair_slugs <= name_slugs, f"shipped pairs with no mediator: {pair_slugs - name_slugs}"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("amino acid", "amino_acid"),
        ("nitric oxide", "nitric_oxide"),
        ("chemokine (c-c motif) ligand 5", "chemokine_c_c_motif_ligand_5"),
        ("  Leading/Trailing  ", "leading_trailing"),
        ("TGF-beta", "tgf_beta"),
    ],
)
def test_term_slug_cases(name, expected):
    assert term_slug(name) == expected


# --- _cell_to_ids coercion edge cases ---------------------------------------------------


@pytest.mark.parametrize(
    "cell,expected",
    [
        (["GO:1", "GO:2"], ["GO:1", "GO:2"]),
        (("GO:1", "GO:2"), ["GO:1", "GO:2"]),
        ("GO:1, GO:2", ["GO:1", "GO:2"]),
        ("GO:1,GO:2 , GO:3", ["GO:1", "GO:2", "GO:3"]),
        (float("nan"), []),
        (None, []),
        ("", []),
        ("   ", []),
        (["GO:1", "", "  ", "GO:2"], ["GO:1", "GO:2"]),  # blanks pruned from a list cell
    ],
)
def test_cell_to_ids(cell, expected):
    assert _cell_to_ids(cell) == expected


# --- normalize_go_id_table: input-validation contracts ----------------------------------


def test_normalize_reads_from_csv_path(tmp_path):
    csv = tmp_path / "t.csv"
    pd.DataFrame(
        {"Production": ["GO:1, GO:2"], "Response": ["GO:3"]},
        index=pd.Index(["x"], name="interaction"),
    ).to_csv(csv)
    # passing the path (str) must read + normalize identically to passing the frame.
    assert normalize_go_id_table(str(csv)) == {"x": (["GO:1", "GO:2"], ["GO:3"])}


def test_normalize_rejects_non_dataframe_non_path():
    with pytest.raises(TypeError):
        normalize_go_id_table(42)


def test_normalize_rejects_missing_columns():
    bad = pd.DataFrame({"foo": [["GO:1"]], "bar": [["GO:2"]]}, index=["x"])
    with pytest.raises(ValueError, match="Production/Response"):
        normalize_go_id_table(bad)


# --- concordance: report-level + shipped-as-path branches -------------------------------


def test_empty_report_has_zero_mean_jaccard():
    rep = concordance({}, {})
    assert isinstance(rep, ConcordanceReport)
    assert rep.n_terms == 0
    assert rep.mean_jaccard == 0.0


def test_concordance_resolves_shipped_from_bench_path(bench_path):
    # shipped given as a path (not a preloaded dict) -> load_shipped resolves the 133 pairs.
    rep = concordance({}, bench_path)
    assert rep.n_terms == 133
    # nothing regenerated -> every shipped term is a drop-out, mean Jaccard 0.
    assert len(rep.dropped_terms) == 133
    assert rep.mean_jaccard == 0.0
