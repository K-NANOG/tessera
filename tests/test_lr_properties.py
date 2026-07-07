"""Property-based + boundary tests for the LR prior: the pure edge-support scorer and the loader.

02-01 ships ``lr_edge_support`` as a *pure, resource-agnostic* set-algebra scorer — exactly the
shape that should be pinned with algebraic invariants rather than a couple of hand examples. We
drive Hypothesis through the public scorer over synthetic edge tables to lock its contracts:
forward/reverse swap symmetry, count↔list consistency, membership soundness, superset
monotonicity, and row-counting (the scorer counts rows; canonicalization is the *loader's* job —
the layering the VERIFY pass established when it fixed the multiset bug). A naive set-based
reference gives a differential (model-based) check.

The scorer is plain pandas/stdlib, so the property + boundary tests need NO ``liana`` and run on a
bare machine. Only the loader-integration tests at the bottom require the ``lr`` extra; they
skip cleanly without it.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tessera.lr import LREdgeSupport, lr_edge_support

# Gene-symbol-shaped tokens kept tiny so collisions (the interesting case) actually happen.
_token = st.text(alphabet="ABCD", min_size=1, max_size=2)
_genes = st.sets(_token, max_size=6)
_edge_pairs = st.lists(st.tuples(_token, _token), max_size=10)


def _edges(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Build a canonical ``['ligand','receptor']`` table from (ligand, receptor) pairs."""
    return pd.DataFrame(list(pairs), columns=["ligand", "receptor"])


def _ref_support(prod, resp, pairs) -> tuple[int, int]:
    """Independent naive reference: count matching rows directly (differential oracle)."""
    p, r = set(prod), set(resp)
    fwd = sum(1 for lig, rec in pairs if lig in p and rec in r)
    rev = sum(1 for lig, rec in pairs if lig in r and rec in p)
    return fwd, rev


# --- algebraic invariants of the pure scorer --------------------------------------------


@given(prod=_genes, resp=_genes, pairs=_edge_pairs)
def test_swap_production_response_swaps_forward_reverse(prod, resp, pairs):
    """The defining symmetry: swapping production/response swaps forward and reverse counts."""
    edges = _edges(pairs)
    base = lr_edge_support(prod, resp, edges)
    swapped = lr_edge_support(resp, prod, edges)
    assert base.n_forward == swapped.n_reverse
    assert base.n_reverse == swapped.n_forward
    assert frozenset(base.forward_edges) == frozenset(swapped.reverse_edges)


@given(prod=_genes, resp=_genes, pairs=_edge_pairs)
def test_counts_match_matched_edge_lists(prod, resp, pairs):
    """``n_forward``/``n_reverse`` are exactly the lengths of the reported edge lists."""
    s = lr_edge_support(prod, resp, _edges(pairs))
    assert s.n_forward == len(s.forward_edges)
    assert s.n_reverse == len(s.reverse_edges)


@given(prod=_genes, resp=_genes, pairs=_edge_pairs)
def test_matched_edges_satisfy_membership_predicate(prod, resp, pairs):
    """Every reported edge actually satisfies the orientation predicate it was filed under."""
    p, r = frozenset(prod), frozenset(resp)
    s = lr_edge_support(prod, resp, _edges(pairs))
    for lig, rec in s.forward_edges:
        assert lig in p and rec in r
    for lig, rec in s.reverse_edges:
        assert lig in r and rec in p


@given(prod=_genes, resp=_genes, pairs=_edge_pairs)
def test_differential_against_naive_reference(prod, resp, pairs):
    """The scorer agrees row-for-row with an independent set-based reference implementation."""
    s = lr_edge_support(prod, resp, _edges(pairs))
    assert (s.n_forward, s.n_reverse) == _ref_support(prod, resp, pairs)


@given(prod=_genes, extra=_genes, resp=_genes, pairs=_edge_pairs)
def test_forward_count_is_monotone_in_production(prod, extra, resp, pairs):
    """Enlarging the production set can only add forward edges, never remove them."""
    edges = _edges(pairs)
    small = lr_edge_support(prod, resp, edges).n_forward
    large = lr_edge_support(set(prod) | set(extra), resp, edges).n_forward
    assert large >= small


@given(resp=_genes, pairs=_edge_pairs)
def test_empty_production_yields_no_forward(resp, pairs):
    """A forward edge needs a ligand in production; empty production ⇒ zero forward."""
    s = lr_edge_support([], resp, _edges(pairs))
    assert s.n_forward == 0


@given(prod=_genes, resp=_genes, pairs=_edge_pairs)
def test_duplicated_rows_double_their_contribution(prod, resp, pairs):
    """The scorer counts ROWS (multiset). Duplicating the table doubles both counts.

    This pins the layering the VERIFY pass fixed: ``lr_edge_support`` stays a pure row counter;
    deduplication to a canonical edge set is ``load_lr_resource``'s responsibility, not the
    scorer's. Caller-supplied duplicate rows are therefore faithfully double-counted.
    """
    edges = _edges(pairs)
    once = lr_edge_support(prod, resp, edges)
    twice = lr_edge_support(prod, resp, _edges(pairs + pairs))
    assert twice.n_forward == 2 * once.n_forward
    assert twice.n_reverse == 2 * once.n_reverse


# --- boundary / error contracts ---------------------------------------------------------


@pytest.mark.parametrize("bad", ["", "LENIENT", "Strict", "loose", "any"])
def test_invalid_policy_raises_value_error(bad):
    """Policy is a closed, case-sensitive vocabulary; anything else is a hard ValueError."""
    edges = _edges([("A", "X")])
    with pytest.raises(ValueError, match="policy"):
        lr_edge_support(["A"], ["X"], edges, policy=bad)


def test_empty_edge_table_scores_zero_no_crash():
    empty = pd.DataFrame({"ligand": [], "receptor": []})
    s = lr_edge_support(["A"], ["X"], empty)
    assert isinstance(s, LREdgeSupport)
    assert s.n_forward == 0 and s.n_reverse == 0
    assert s.forward_edges == () and s.reverse_edges == ()


def test_nan_cells_do_not_match_and_do_not_crash():
    """Resource cells can be NaN; ``x in frozenset`` is simply False, never an error."""
    edges = pd.DataFrame({"ligand": ["A", float("nan")], "receptor": [float("nan"), "X"]})
    s = lr_edge_support(["A"], ["X"], edges)
    assert s.n_forward == 0 and s.n_reverse == 0


def test_strict_equals_lenient_on_plain_exploded_table():
    """With no ``*_complex`` columns, strict and lenient are identical by construction (02-01)."""
    edges = _edges([("A", "X"), ("B", "Y"), ("A", "Y")])
    prod, resp = ["A", "B"], ["X", "Y"]
    lenient = lr_edge_support(prod, resp, edges, policy="lenient")
    strict = lr_edge_support(prod, resp, edges, policy="strict")
    assert (strict.n_forward, strict.n_reverse) == (lenient.n_forward, lenient.n_reverse)


def test_strict_requires_all_subunits_present():
    """Strict over ``*_complex`` grouping: a partially present complex does NOT count."""
    edges = pd.DataFrame(
        {
            "ligand": ["A", "B", "C"],
            "receptor": ["X", "X", "Z"],
            "ligand_complex": ["A_B", "A_B", "C"],
            "receptor_complex": ["X", "X", "Z"],
        }
    )
    # A_B→X fully present; C→Z fully present. With B absent, A_B is only partially present.
    full = lr_edge_support(["A", "B", "C"], ["X", "Z"], edges, policy="strict")
    assert full.n_forward == 2  # both complexes complete, each grouping counted once
    partial = lr_edge_support(["A", "C"], ["X", "Z"], edges, policy="strict")
    assert partial.n_forward == 1  # A_B incomplete (B missing) → only C→Z survives


def test_strict_counts_reverse_orientation():
    """Strict policy scores the reverse orientation too: receptor-complex⊆prod, ligand⊆resp."""
    edges = pd.DataFrame(
        {
            "ligand": ["A", "B"],
            "receptor": ["X", "X"],
            "ligand_complex": ["A_B", "A_B"],
            "receptor_complex": ["X", "X"],
        }
    )
    # production carries the RECEPTOR (X), response carries the full ligand complex (A,B):
    # that is a reverse strict hit and no forward hit.
    s = lr_edge_support(["X"], ["A", "B"], edges, policy="strict")
    assert s.n_forward == 0
    assert s.n_reverse == 1


# --- loader integration (needs the lr extra) --------------------------------------------

liana = pytest.importorskip("liana", reason="lr extra not installed")
from tessera.lr import load_lr_resource  # noqa: E402


def test_uppercase_false_preserves_source_casing():
    """``uppercase=False`` returns the resource's native casing (mouse Title-case)."""
    df = load_lr_resource("mouseconsensus", uppercase=False)
    assert not df.empty
    # mouseconsensus is mouse Title-case (Dll1, Apoe, ...) — so NOT every ligand is upper-case.
    assert not df["ligand"].str.isupper().all()


def test_loader_is_deterministic():
    """Two loads of the same resource produce identical canonical edge tables."""
    a = load_lr_resource("mouseconsensus")
    b = load_lr_resource("mouseconsensus")
    assert a.equals(b)


def test_human_consensus_is_also_canonical_uppercase_exploded():
    """The symmetric human ``consensus`` cross-check resource obeys the same invariants."""
    df = load_lr_resource("consensus")
    assert list(df.columns) == ["ligand", "receptor"]
    assert not df.empty
    assert df["ligand"].str.isupper().all() and df["receptor"].str.isupper().all()
    assert not df["ligand"].str.contains("_").any()
    assert not df["receptor"].str.contains("_").any()
    assert not df.duplicated().any()  # canonical edge SET, no multiset duplicates


def test_unknown_resource_name_raises():
    with pytest.raises((ValueError, KeyError)):
        load_lr_resource("definitely_not_a_resource_42")


def test_loaded_counts_are_finite_and_positive():
    """Sanity floor on the real resource: thousands of edges, not a degenerate handful."""
    df = load_lr_resource("mouseconsensus")
    assert len(df) > 1000
    assert math.isfinite(len(df))
