"""Behavior tests for the relation-typed GO-ID -> mouse gene-set primitive.

The primitive (`tessera.curate.genes_for_term`) is the unit every benchmark pair is
built from: it expands a GO ID over its relation-typed descendants and unions the mouse-GAF
annotations. Tests assert observable behavior (membership, set algebra) -- not goatools
internals -- so they survive an implementation swap.

`GO:0001819` = "positive regulation of cytokine production": one of the 30 GO IDs whose union
forms the shipped `production_cytokine` pair, and a known annotation parent of Il6 -> IL6.
"""

from __future__ import annotations

import pytest

from tessera import io
from tessera.curate import descendants, genes_for_term, genes_for_terms

CYTOKINE_PROD = "GO:0001819"  # positive regulation of cytokine production


@pytest.fixture(scope="module")
def opts(go_data_path):
    """Common keyword opts pinning the primitive at the pinned GO data dir."""
    return {"data_path": go_data_path}


def test_known_term_nonempty_contains_il6(opts):
    genes = genes_for_term(CYTOKINE_PROD, **opts)
    assert isinstance(genes, set)
    assert genes, "expected a non-empty gene set for a populated cytokine-production term"
    assert all(g == g.upper() for g in genes), "symbols must be upper-cased"
    assert "IL6" in genes  # Il6 -> IL6, reachable only via propagation to descendants


def test_spotcheck_against_shipped_cytokine_pair(opts, bench_path):
    """A cytokine-production GO id's genes should land inside the shipped production pair."""
    prod, _resp = io.load_pairs("cytokine", bench_path)  # already upper-cased
    shipped = set(prod)
    genes = genes_for_term(CYTOKINE_PROD, **opts)
    assert "IL6" in shipped and "IL6" in genes
    overlap = len(genes & shipped) / len(genes)
    assert overlap >= 0.9, f"only {overlap:.2%} of term genes appear in the shipped pair"


def test_propagation_is_monotone(opts):
    narrow = genes_for_term(CYTOKINE_PROD, propagate=False, **opts)
    wide = genes_for_term(CYTOKINE_PROD, propagate=True, **opts)
    assert narrow <= wide
    assert "IL6" in wide and "IL6" not in narrow  # IL6 enters only through descendants


def test_relation_widening_is_monotone(opts):
    isa = genes_for_term(CYTOKINE_PROD, relations={"is_a"}, **opts)
    isa_partof = genes_for_term(CYTOKINE_PROD, relations={"is_a", "part_of"}, **opts)
    assert isa <= isa_partof


def test_evidence_filter_is_subset(opts):
    no_iea = genes_for_term(CYTOKINE_PROD, evidence_exclude={"IEA"}, **opts)
    with_iea = genes_for_term(CYTOKINE_PROD, evidence_exclude=set(), **opts)
    assert no_iea <= with_iea


def test_unknown_id_is_empty_no_exception(opts):
    assert genes_for_term("GO:9999999", **opts) == set()
    assert descendants("GO:9999999", data_path=opts["data_path"]) == set()


def test_determinism(opts):
    a = genes_for_term(CYTOKINE_PROD, **opts)
    b = genes_for_term(CYTOKINE_PROD, **opts)
    assert a == b


def test_genes_for_terms_is_union(opts):
    a = genes_for_term("GO:0001816", **opts)  # cytokine production
    b = genes_for_term(CYTOKINE_PROD, **opts)
    union = genes_for_terms(["GO:0001816", CYTOKINE_PROD], **opts)
    assert union == (a | b)
