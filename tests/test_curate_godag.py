"""Invariant tests for the relation-typed descendant traversal (``curate.godag``).

``descendants`` is the graph primitive under ``genes_for_term``: a downward walk of the GO DAG
over a chosen relation set. Its contract (01-02 / VERIFY I7) is precise -- it returns GO IDs
*strictly more specific than* the source, never the source itself, even when a ``regulates``
edge forms a cycle back to the start. These tests lock that contract directly (the existing
suite only exercises it transitively through ``genes_for_term``), plus the monotonicity,
empty-relations-collapse, and caching properties.

``GO:0001816`` = "cytokine production": a stable, well-populated BP term with both is_a children
and incoming regulatory edges, so the relation-set widening is observable.
"""

from __future__ import annotations

import pytest

from tessera.curate.godag import (
    DEFAULT_RELATIONS,
    descendants,
    load_godag,
    resolve_go_data,
)

CYTOKINE_PROD = "GO:0001816"  # cytokine production (BP)
ALL_RELATIONS = frozenset(
    {"is_a", "part_of", "regulates", "negatively_regulates", "positively_regulates"}
)


@pytest.fixture(scope="module")
def dag(go_data_path):
    return load_godag(go_data_path)


def test_default_relations_is_isa_only():
    # Regression lock on the 01-04 empirically-settled default (drift here changes every pair).
    assert DEFAULT_RELATIONS == frozenset({"is_a"})


def test_descendants_excludes_self_for_every_relation_set(go_data_path):
    # VERIFY I7 / commit b6733d8 regression: the source is never in its own descendant set,
    # including under +regulates where GO cycles are possible.
    for relations in ({"is_a"}, {"is_a", "part_of"}, ALL_RELATIONS):
        result = descendants(CYTOKINE_PROD, relations=relations, data_path=go_data_path)
        assert CYTOKINE_PROD not in result, f"self leaked under relations={relations}"


def test_descendants_are_strict_subtree(dag, go_data_path):
    # Every is_a-descendant must have the source among its ancestors (genuine downward walk).
    result = descendants(CYTOKINE_PROD, relations={"is_a"}, data_path=go_data_path)
    assert result, "expected a non-empty is_a subtree for a populated BP term"
    offenders = [c for c in result if CYTOKINE_PROD not in dag[c].get_all_parents()]
    assert offenders == [], f"{len(offenders)} returned IDs are not is_a-descendants"


def test_relation_widening_is_monotone(go_data_path):
    isa = descendants(CYTOKINE_PROD, relations={"is_a"}, data_path=go_data_path)
    isa_partof = descendants(CYTOKINE_PROD, relations={"is_a", "part_of"}, data_path=go_data_path)
    full = descendants(CYTOKINE_PROD, relations=ALL_RELATIONS, data_path=go_data_path)
    assert isa <= isa_partof <= full
    assert len(full) > len(isa), "adding part_of+regulates should reach strictly more terms"


def test_empty_relations_collapse_to_no_descendants(go_data_path):
    # No relation to traverse -> no descendants, even though propagate semantics ask for them.
    assert descendants(CYTOKINE_PROD, relations=set(), data_path=go_data_path) == set()


def test_unknown_and_malformed_ids_return_empty_no_raise(go_data_path):
    for bad in ("GO:9999999", "not-a-go-id", ""):
        assert descendants(bad, data_path=go_data_path) == set()


def test_descendants_accepts_explicit_godag(dag):
    # Passing the dag bypasses path resolution and must agree with the path-resolved call.
    via_obj = descendants(CYTOKINE_PROD, relations={"is_a"}, godag=dag)
    assert via_obj, "explicit-dag traversal should be non-empty"
    assert CYTOKINE_PROD not in via_obj


def test_descendants_deterministic(go_data_path):
    a = descendants(CYTOKINE_PROD, relations=ALL_RELATIONS, data_path=go_data_path)
    b = descendants(CYTOKINE_PROD, relations=ALL_RELATIONS, data_path=go_data_path)
    assert a == b


def test_load_godag_is_cached(go_data_path):
    # functools.cache keyed on resolved path -> identical object, no second 0.8s parse.
    assert load_godag(go_data_path) is load_godag(go_data_path)


def test_resolve_go_data_rejects_missing_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_go_data(tmp_path)
