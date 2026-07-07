"""Behavior tests for the ligand–receptor prior: resource loading + edge-support scorer.

The whole module is skipped if the optional ``lr`` extra (``liana``) is absent, so the suite
stays green on a machine without it — mirroring how the curate tests tolerate their optional dep.
Tests assert observable behavior: casing (Pitfall 2), complex explosion (Pitfall 3), forward/reverse
direction independence, and lenient≥strict policy ordering.
"""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("liana", reason="lr extra not installed (pip install 'tessera[lr]')")

import tessera as cb
from tessera import io
from tessera.lr import LREdgeSupport, load_lr_resource, lr_edge_support


@pytest.fixture(scope="module")
def edges() -> pd.DataFrame:
    return load_lr_resource()  # mouseconsensus, exploded + upper-cased


def test_resource_loads_canonical_exploded_uppercase(edges):
    assert list(edges.columns) == ["ligand", "receptor"]
    assert not edges.empty
    assert edges["ligand"].str.isupper().all()
    assert edges["receptor"].str.isupper().all()
    # explosion happened: no '_'-joined complex survives in any cell
    assert not edges["ligand"].str.contains("_").any()
    assert not edges["receptor"].str.contains("_").any()


def test_resource_is_canonical_edge_set_no_duplicates(edges):
    """The loaded table is an edge SET, not a multiset.

    ``explode_complexes`` lists the same single-subunit (ligand, receptor) edge once per complex
    sharing the subunit (receptor heterodimers especially), so the raw exploded frame carries
    direction-skewed duplicate edges that would inflate reverse counts and corrupt the audit's
    forward-vs-reverse direction-sanity signal. ``load_lr_resource`` must deduplicate.
    """
    assert not edges.duplicated().any(), "canonical edge table must contain no duplicate edges"


def test_ligands_intersect_benchmark_symbols(edges, bench_path):
    """End-to-end casing proof: upper-cased ligands hit real benchmark gene symbols."""
    bench_symbols: set[str] = set()
    for term in io.list_terms(bench_path):
        prod, resp = io.load_pairs(term, bench_path)
        bench_symbols.update(prod)
        bench_symbols.update(resp)
    assert bench_symbols, "expected a non-empty benchmark symbol universe"
    assert set(edges["ligand"]) & bench_symbols, "no ligand intersects benchmark — casing wrong?"


def test_edge_support_forward_reverse_independent():
    table = pd.DataFrame({"ligand": ["A", "B"], "receptor": ["X", "Y"]})
    fwd = lr_edge_support(["A"], ["X"], table)
    assert isinstance(fwd, LREdgeSupport)
    assert fwd.n_forward == 1 and fwd.n_reverse == 0
    assert fwd.forward_edges == (("A", "X"),)

    swapped = lr_edge_support(["X"], ["A"], table)
    assert swapped.n_forward == 0 and swapped.n_reverse == 1
    assert swapped.reverse_edges == (("A", "X"),)


def test_edge_support_zero_overlap_no_crash():
    table = pd.DataFrame({"ligand": ["A"], "receptor": ["X"]})
    s = lr_edge_support([], [], table)
    assert s.n_forward == 0 and s.n_reverse == 0
    s2 = lr_edge_support(["Q"], ["Z"], table)
    assert s2.n_forward == 0 and s2.n_reverse == 0


def test_strict_policy_le_lenient_on_complexes():
    """With un-exploded *_complex columns, strict (all subunits) ≤ lenient (any subunit)."""
    # ligand complex A_B, receptor complex X — exploded to two subunit rows
    table = pd.DataFrame(
        {
            "ligand": ["A", "B"],
            "receptor": ["X", "X"],
            "ligand_complex": ["A_B", "A_B"],
            "receptor_complex": ["X", "X"],
        }
    )
    prod, resp = ["A"], ["X"]  # only subunit A present, not B
    lenient = lr_edge_support(prod, resp, table, policy="lenient")
    strict = lr_edge_support(prod, resp, table, policy="strict")
    assert lenient.n_forward >= strict.n_forward
    assert lenient.n_forward == 1  # any-subunit hit
    assert strict.n_forward == 0  # B missing → complex not fully present


def test_top_level_exports():
    assert cb.load_lr_resource is load_lr_resource
    assert cb.lr_edge_support is lr_edge_support
    assert cb.LREdgeSupport is LREdgeSupport
