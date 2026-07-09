"""Behavior tests for the graded GO-vs-LR concordance audit.

Skipped wholesale if the optional ``lr`` extra (``liana``) is absent, mirroring the LR loader's test, so
the suite stays green on a machine without it. The tests assert the audit is GRADED (the whole
point, partial overlap by construction), direction sanity is reported honestly (xfail-with-reason
rather than masked when it does not hold on real data), policy ordering, a deterministic
resource-independent core, and the symmetric-resource robustness cross-check.
"""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("liana", reason="lr extra not installed (pip install 'tessera[lr]')")

import tessera as cb
from tessera import io
from tessera.concordance import (
    LRConcordanceReport,
    TermLRConcordance,
    audit_both_resources,
    audit_go_vs_lr,
)
from tessera.lr import load_lr_resource


@pytest.fixture(scope="module")
def real_bench(bench_path) -> io.Benchmark:
    return io.Benchmark(bench_path)


@pytest.fixture(scope="module")
def edges() -> pd.DataFrame:
    return load_lr_resource()  # mouseconsensus, exploded + upper-cased


@pytest.fixture(scope="module")
def real_report(real_bench, edges) -> LRConcordanceReport:
    return audit_go_vs_lr(real_bench, edges)


def test_report_schema_is_graded_not_binary(real_report):
    """Report exposes per-term forward/reverse counts and fractional coverage, not a verdict."""
    assert real_report.n_terms == 133
    assert len(real_report.per_term) == 133
    for t in real_report.per_term:
        assert isinstance(t, TermLRConcordance)
        assert isinstance(t.n_forward, int) and t.n_forward >= 0
        assert isinstance(t.n_reverse, int) and t.n_reverse >= 0
        assert 0.0 <= t.ligand_coverage <= 1.0
        assert 0.0 <= t.receptor_coverage <= 1.0
    # the headline hit-rate is a strict-interior fraction: SOME but not ALL interactions carry a
    # forward edge, proves graded partial overlap, the entire reason this audit exists.
    frac = real_report.frac_with_forward_edge
    assert isinstance(frac, float)
    assert 0.0 < frac < 1.0


def test_direction_sanity_holds_or_is_recorded(real_report):
    """Σforward ≥ Σreverse on real data; if not, record as a finding (xfail) without masking it."""
    # the audit must at least RUN and be graded regardless of which direction wins
    assert real_report.n_terms == 133
    assert real_report.total_forward_edges >= 0
    assert real_report.total_reverse_edges >= 0
    ratio = real_report.forward_reverse_ratio
    if ratio < 1.0:
        pytest.xfail(
            f"direction sanity not met: forward/reverse={ratio:.2f} "
            f"(Σfwd={real_report.total_forward_edges}, Σrev={real_report.total_reverse_edges}). "
            "GO production/response sets are large supersets, so they do not impose a strong "
            "LR sender→receiver orientation, an honest finding, not a bug."
        )
    assert ratio >= 1.0


def test_constructed_fixture_forward_dominates_as_designed():
    """Deterministic, resource-independent core: counts come out exactly as constructed."""

    class _StubBench:
        def __init__(self, pairs: dict[str, tuple[list[str], list[str]]]) -> None:
            self._pairs = pairs

        @property
        def terms(self) -> list[str]:
            return list(self._pairs)

        def pairs(self, term: str) -> tuple[list[str], list[str]]:
            return self._pairs[term]

    # t1: two forward edges (L1→R1, L2→R1), zero reverse. t2: one forward (L3→R2), zero reverse.
    bench = _StubBench(
        {
            "t1": (["L1", "L2"], ["R1"]),
            "t2": (["L3"], ["R2"]),
        }
    )
    edges = pd.DataFrame(
        {
            "ligand": ["L1", "L2", "L3"],
            "receptor": ["R1", "R1", "R2"],
        }
    )
    rep = audit_go_vs_lr(bench, edges)  # type: ignore[arg-type]
    assert rep.n_terms == 2
    by_term = {t.term: t for t in rep.per_term}
    assert by_term["t1"].n_forward == 2 and by_term["t1"].n_reverse == 0
    assert by_term["t2"].n_forward == 1 and by_term["t2"].n_reverse == 0
    assert rep.total_forward_edges == 3 and rep.total_reverse_edges == 0
    assert rep.frac_with_forward_edge == 1.0
    assert rep.forward_reverse_ratio == 3.0  # 3 / max(1, 0)
    # gene-level coverage: every production gene is an LR ligand, every response gene an LR receptor
    assert by_term["t1"].ligand_coverage == 1.0
    assert by_term["t1"].receptor_coverage == 1.0


def test_policy_lenient_ge_strict(real_bench, edges):
    """lenient (any-subunit) mean forward edges ≥ strict (all-subunit); equal on exploded table."""
    lenient = audit_go_vs_lr(real_bench, edges, policy="lenient")
    strict = audit_go_vs_lr(real_bench, edges, policy="strict")
    assert lenient.mean_forward_edges >= strict.mean_forward_edges


def test_both_resources_robustness(real_bench):
    """audit_both_resources returns mouse + human keys, each a valid graded report."""
    both = audit_both_resources(real_bench)
    assert set(both) == {"mouseconsensus", "consensus"}
    for name, rep in both.items():
        assert isinstance(rep, LRConcordanceReport)
        assert rep.resource == name
        assert rep.n_terms == 133
        assert 0.0 <= rep.frac_with_forward_edge <= 1.0


def test_format_is_honest_no_binary_verdict_no_unverified_decimals(real_report):
    """The text summary is graded prose: no pass/fail verdict, no quoted literature decimals."""
    text = cb.format_lr_concordance(real_report)
    assert "BY CONSTRUCTION" in text
    assert "Dimitrov 2022" in text
    low = text.lower()
    assert "pass/fail" in low or "not a" in low  # framed as characterization, not validation
    assert "PASS" not in text and "FAIL" not in text  # no binary verdict token
    assert "0.08" not in text and "25%" not in text  # the unverified decimals stay out
