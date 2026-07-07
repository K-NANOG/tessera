"""Property-based + branch/boundary tests for the graded GO-vs-LR concordance audit.

The audit's headline numbers (``frac_with_forward_edge``, ``forward_reverse_ratio``, the mean
coverages) ARE the construct-characterization claim, so they must be exact aggregations of the
per-term source of truth, not merely plausible. These tests:

* lock the aggregate↔per-term identities with Hypothesis over synthetic ``TermLRConcordance``
  lists (the report is a pure dataclass — no ``liana`` needed);
* exercise BOTH formatter branches — including the reverse-dominates branch that real data
  never triggers (real fwd/rev ≈ 1.05), so the example-based suite leaves it dead;
* lock the empty-benchmark boundary the VERIFY pass flagged (no ZeroDivisionError);
* differentially check the audit core against a naive reference over a stub benchmark.

Everything here drives ``audit_go_vs_lr`` with an explicit edge table + a stub benchmark, so the
core is resource-independent and runs WITHOUT the ``lr`` extra. Only the two real-resource
robustness tests at the bottom require ``liana`` + the benchmark data; they skip cleanly.
"""

from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import tessera as cb
from tessera.concordance import (
    LRConcordanceReport,
    TermLRConcordance,
    audit_go_vs_lr,
    format_lr_concordance,
)


class _StubBench:
    """Minimal Benchmark duck-type: just ``terms`` and ``pairs(term)`` (what the audit uses)."""

    def __init__(self, pairs: dict[str, tuple[list[str], list[str]]]) -> None:
        self._pairs = pairs

    @property
    def terms(self) -> list[str]:
        return list(self._pairs)

    def pairs(self, term: str) -> tuple[list[str], list[str]]:
        return self._pairs[term]


def _edges(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(list(pairs), columns=["ligand", "receptor"])


# A strategy over per-term records — the report aggregates these and nothing else.
_term = st.builds(
    TermLRConcordance,
    term=st.text(alphabet="abcdefg", min_size=1, max_size=4),
    n_forward=st.integers(min_value=0, max_value=20),
    n_reverse=st.integers(min_value=0, max_value=20),
    n_production=st.integers(min_value=0, max_value=50),
    n_response=st.integers(min_value=0, max_value=50),
    ligand_coverage=st.floats(min_value=0.0, max_value=1.0),
    receptor_coverage=st.floats(min_value=0.0, max_value=1.0),
)
_terms = st.lists(_term, min_size=1, max_size=30)


# --- aggregate ↔ per-term identities ----------------------------------------------------


@given(terms=_terms)
def test_means_are_exact_aggregations(terms):
    rep = LRConcordanceReport(tuple(terms))
    n = rep.n_terms
    assert rep.total_forward_edges == sum(t.n_forward for t in terms)
    assert rep.total_reverse_edges == sum(t.n_reverse for t in terms)
    assert rep.mean_forward_edges == pytest.approx(rep.total_forward_edges / n)
    assert rep.mean_reverse_edges == pytest.approx(rep.total_reverse_edges / n)
    assert rep.mean_ligand_coverage == pytest.approx(sum(t.ligand_coverage for t in terms) / n)
    assert rep.mean_receptor_coverage == pytest.approx(sum(t.receptor_coverage for t in terms) / n)


@given(terms=_terms)
def test_fractions_bounded_and_forward_implies_any(terms):
    rep = LRConcordanceReport(tuple(terms))
    assert 0.0 <= rep.frac_with_forward_edge <= 1.0
    assert 0.0 <= rep.frac_with_any_edge <= 1.0
    # a forward edge is an edge, so the forward hit-rate can never exceed the any-edge hit-rate.
    assert rep.frac_with_forward_edge <= rep.frac_with_any_edge


@given(terms=_terms)
def test_forward_reverse_ratio_matches_definition(terms):
    rep = LRConcordanceReport(tuple(terms))
    expected = rep.total_forward_edges / max(1, rep.total_reverse_edges)
    assert rep.forward_reverse_ratio == pytest.approx(expected)


@given(terms=_terms, k=st.integers(min_value=0, max_value=35))
def test_best_and_worst_terms_orderings(terms, k):
    rep = LRConcordanceReport(tuple(terms))
    best = rep.best_terms(k)
    worst = rep.worst_terms(k)
    assert len(best) == min(k, rep.n_terms)
    assert len(worst) == min(k, rep.n_terms)
    # best is forward-descending, worst is forward-ascending
    assert [t.n_forward for t in best] == sorted((t.n_forward for t in best), reverse=True)
    assert [t.n_forward for t in worst] == sorted(t.n_forward for t in worst)
    if k >= 1 and rep.n_terms >= 1:
        # the strongest term has at least as many forward edges as the weakest
        assert best[0].n_forward >= worst[0].n_forward


def test_empty_report_is_all_zero_no_division_error():
    """The VERIFY boundary: an empty per-term list must not divide by zero."""
    rep = LRConcordanceReport(())
    assert rep.n_terms == 0
    assert rep.frac_with_forward_edge == 0.0
    assert rep.frac_with_any_edge == 0.0
    assert rep.mean_forward_edges == 0.0
    assert rep.mean_reverse_edges == 0.0
    assert rep.mean_ligand_coverage == 0.0
    assert rep.mean_receptor_coverage == 0.0
    assert rep.forward_reverse_ratio == 0.0  # max(1, 0) guard
    assert rep.worst_terms(5) == [] and rep.best_terms(5) == []


def test_empty_benchmark_audit_runs_clean():
    """End-to-end empty case: auditing a benchmark with no terms yields an empty graded report."""
    rep = audit_go_vs_lr(_StubBench({}), _edges([("L", "R")]))  # type: ignore[arg-type]
    assert rep.n_terms == 0
    assert rep.frac_with_forward_edge == 0.0


# --- audit core: differential against a naive reference ---------------------------------


@given(
    prod=st.lists(st.text(alphabet="LR", min_size=1, max_size=2), max_size=5),
    resp=st.lists(st.text(alphabet="LR", min_size=1, max_size=2), max_size=5),
    pairs=st.lists(
        st.tuples(
            st.text(alphabet="LR", min_size=1, max_size=2),
            st.text(alphabet="LR", min_size=1, max_size=2),
        ),
        max_size=8,
    ),
)
def test_audit_per_term_matches_naive_reference(prod, resp, pairs):
    """One-term audit equals a hand-rolled set-based count — pins the audit's core arithmetic."""
    edges = _edges(pairs)
    rep = audit_go_vs_lr(_StubBench({"t": (prod, resp)}), edges)  # type: ignore[arg-type]
    t = rep.per_term[0]
    p, r = set(prod), set(resp)
    ref_fwd = sum(1 for lig, rec in pairs if lig in p and rec in r)
    ref_rev = sum(1 for lig, rec in pairs if lig in r and rec in p)
    assert (t.n_forward, t.n_reverse) == (ref_fwd, ref_rev)
    assert t.n_production == len(p) and t.n_response == len(r)


def test_audit_is_deterministic():
    bench = _StubBench({"a": (["L1"], ["R1"]), "b": (["L2"], ["R2"])})
    edges = _edges([("L1", "R1"), ("L2", "R2")])
    r1 = audit_go_vs_lr(bench, edges)  # type: ignore[arg-type]
    r2 = audit_go_vs_lr(bench, edges)  # type: ignore[arg-type]
    assert r1.per_term == r2.per_term


def test_audit_policy_strict_equals_lenient_without_complex_columns():
    """No ``*_complex`` columns ⇒ strict and lenient audits are identical, term for term."""
    bench = _StubBench({"t": (["A", "B"], ["X"])})
    edges = _edges([("A", "X"), ("B", "X")])
    lenient = audit_go_vs_lr(bench, edges, policy="lenient")  # type: ignore[arg-type]
    strict = audit_go_vs_lr(bench, edges, policy="strict")  # type: ignore[arg-type]
    assert lenient.per_term == strict.per_term


# --- formatter: both branches + honesty constraints -------------------------------------


def _report_with_direction(forward_dominant: bool) -> LRConcordanceReport:
    """Construct a report whose Σforward {>,<} Σreverse to drive each formatter branch."""
    if forward_dominant:
        term = TermLRConcordance("t", n_forward=5, n_reverse=1, n_production=3,
                                 n_response=3, ligand_coverage=0.5, receptor_coverage=0.5)
    else:
        term = TermLRConcordance("t", n_forward=1, n_reverse=5, n_production=3,
                                 n_response=3, ligand_coverage=0.5, receptor_coverage=0.5)
    return LRConcordanceReport((term,))


def _assert_honest(text: str) -> None:
    """Invariants every formatter output must satisfy regardless of branch (Pitfall 5)."""
    assert "BY CONSTRUCTION" in text
    assert "Dimitrov 2022" in text
    assert "PASS" not in text and "FAIL" not in text  # no binary verdict token
    assert "0.08" not in text and "25%" not in text  # unverified literature decimals stay out


def test_formatter_forward_dominates_branch():
    text = format_lr_concordance(_report_with_direction(forward_dominant=True))
    _assert_honest(text)
    assert "forward dominates reverse" in text
    assert text.rstrip().endswith("sender→receiver.")


def test_formatter_reverse_dominates_branch_is_recorded_not_masked():
    """The branch real data never hits: reverse ≥ forward must read as a recorded finding."""
    text = format_lr_concordance(_report_with_direction(forward_dominant=False))
    _assert_honest(text)
    assert "NOT met" in text  # direction-sanity failure is surfaced, not hidden
    assert "recorded as a finding" in text
    assert "forward dominates reverse" not in text


def test_formatter_includes_custom_title_and_metadata():
    rep = _report_with_direction(forward_dominant=True)
    text = format_lr_concordance(rep, title="MY-AUDIT")
    assert "MY-AUDIT" in text
    assert rep.resource in text  # resource + policy are echoed in the header
    assert rep.policy in text
    # the headline graded numbers are present
    assert "interactions audited" in text
    assert "with ≥1 forward LR edge" in text


def test_top_level_concordance_exports_are_wired():
    assert cb.audit_go_vs_lr is audit_go_vs_lr
    assert cb.format_lr_concordance is format_lr_concordance
    assert cb.LRConcordanceReport is LRConcordanceReport
    assert cb.TermLRConcordance is TermLRConcordance


# --- real-resource robustness (needs the lr extra + benchmark data) ----------------------


def test_both_resources_agree_on_direction_sign(bench_path):
    """Mouse and human consensus must AGREE on direction sign — the post-VERIFY robustness claim.

    The duplicate-edge bug made the two disagree spuriously; on the canonical edge set both
    resources show forward weakly dominating. Disagreement would flag a casing/orthology (or
    regression) artifact, not biology.
    """
    pytest.importorskip("liana", reason="lr extra not installed")
    from tessera import io
    from tessera.concordance import audit_both_resources

    both = audit_both_resources(io.Benchmark(bench_path))
    assert set(both) == {"mouseconsensus", "consensus"}
    mouse = both["mouseconsensus"].forward_reverse_ratio
    human = both["consensus"].forward_reverse_ratio
    # both ≥ 1.0 (forward weakly dominates) — they agree on which direction wins.
    assert mouse >= 1.0 and human >= 1.0


def test_real_audit_hit_rate_is_strictly_interior(bench_path):
    """On real data the forward hit-rate is a graded fraction strictly inside (0, 1)."""
    pytest.importorskip("liana", reason="lr extra not installed")
    from tessera import io
    from tessera.lr import load_lr_resource

    rep = audit_go_vs_lr(io.Benchmark(bench_path), load_lr_resource("mouseconsensus"))
    assert rep.n_terms == 133
    assert 0.0 < rep.frac_with_forward_edge < 1.0
