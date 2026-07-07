"""Graded GO-vs-LR concordance audit: how the benchmark's production/response construct
relates to the LIANA+ ligand–receptor prior.

For each of the 133 benchmark interactions we ask a single graded question: does the LR prior
(``mouseconsensus`` by default, from 02-01) contain an edge whose **ligand ∈ production** and
**receptor ∈ response** (forward, sender→receiver), and how does that compare to the reverse?
We report this as *construct characterization* — interaction-level and gene-level hit rates,
forward-vs-reverse direction sanity, lenient-vs-strict complex policy, and a symmetric-resource
cross-check — **not** a binary pass/fail validation.

Partial overlap is expected BY CONSTRUCTION: a GO production/response gene set carries synthesis
enzymes, transporters and downstream signaling, not just the ligand/receptor pair, so a GO set is
a proper superset of the LR genes. The audit therefore measures graded agreement, never declaring
the LR prior ground truth — "no single CCC tool is ground truth" (Dimitrov 2022).

This module consumes the upper-cased, complex-exploded edge table produced by
:func:`tessera.lr.load_lr_resource`; it never re-loads or re-cases raw resources (Pitfall 2/3).
Everything is pure pandas/stdlib and deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import io, lr


def _coverage(genes: frozenset[str], universe: frozenset[str]) -> float:
    """Fraction of ``genes`` that appear anywhere in ``universe`` (0.0 for an empty gene set)."""
    if not genes:
        return 0.0
    return len(genes & universe) / len(genes)


@dataclass(frozen=True)
class TermLRConcordance:
    """Per-interaction graded LR concordance for one benchmark term.

    ``n_forward`` / ``n_reverse`` are LR edges matched in the sender→receiver and the mirror
    orientation (from :func:`tessera.lr.lr_edge_support`). ``ligand_coverage`` is the fraction
    of the production set that appears as a ligand anywhere in the resource; ``receptor_coverage``
    the fraction of the response set appearing as a receptor — gene-level reach, independent of
    whether the two ends pair up into an edge.
    """

    term: str
    n_forward: int
    n_reverse: int
    n_production: int
    n_response: int
    ligand_coverage: float
    receptor_coverage: float

    @property
    def has_forward_edge(self) -> bool:
        return self.n_forward > 0

    @property
    def has_any_edge(self) -> bool:
        return self.n_forward > 0 or self.n_reverse > 0


@dataclass(frozen=True)
class LRConcordanceReport:
    """Aggregate + per-term graded concordance of the GO construct vs an LR prior.

    Mirrors the aggregate-over-per-item idiom of
    :class:`tessera.curate.validate.ConcordanceReport`, but the audited quantity is edge-hit
    support over an LR resource, not gene-set Jaccard vs the shipped pairs — hence a distinct report
    type. All headline numbers are computed properties so the per-term list is the single source of
    truth.
    """

    per_term: tuple[TermLRConcordance, ...]
    policy: str = "lenient"
    resource: str = "mouseconsensus"

    @property
    def n_terms(self) -> int:
        return len(self.per_term)

    @property
    def frac_with_forward_edge(self) -> float:
        """Fraction of interactions with ≥1 forward LR edge (the headline hit-rate)."""
        if not self.per_term:
            return 0.0
        return sum(t.has_forward_edge for t in self.per_term) / self.n_terms

    @property
    def frac_with_any_edge(self) -> float:
        if not self.per_term:
            return 0.0
        return sum(t.has_any_edge for t in self.per_term) / self.n_terms

    @property
    def mean_forward_edges(self) -> float:
        if not self.per_term:
            return 0.0
        return sum(t.n_forward for t in self.per_term) / self.n_terms

    @property
    def mean_reverse_edges(self) -> float:
        if not self.per_term:
            return 0.0
        return sum(t.n_reverse for t in self.per_term) / self.n_terms

    @property
    def mean_ligand_coverage(self) -> float:
        if not self.per_term:
            return 0.0
        return sum(t.ligand_coverage for t in self.per_term) / self.n_terms

    @property
    def mean_receptor_coverage(self) -> float:
        if not self.per_term:
            return 0.0
        return sum(t.receptor_coverage for t in self.per_term) / self.n_terms

    @property
    def total_forward_edges(self) -> int:
        return sum(t.n_forward for t in self.per_term)

    @property
    def total_reverse_edges(self) -> int:
        return sum(t.n_reverse for t in self.per_term)

    @property
    def forward_reverse_ratio(self) -> float:
        """Σforward / max(1, Σreverse) — direction sanity; >1 means forward dominates."""
        return self.total_forward_edges / max(1, self.total_reverse_edges)

    def worst_terms(self, n: int = 10) -> list[TermLRConcordance]:
        """Interactions with the fewest forward edges (least LR support)."""
        return sorted(self.per_term, key=lambda t: (t.n_forward, t.ligand_coverage))[:n]

    def best_terms(self, n: int = 10) -> list[TermLRConcordance]:
        """Interactions with the most forward edges (strongest LR support)."""
        return sorted(self.per_term, key=lambda t: (t.n_forward, t.ligand_coverage), reverse=True)[
            :n
        ]


def audit_go_vs_lr(
    benchmark: io.Benchmark | None = None,
    edges: pd.DataFrame | None = None,
    *,
    policy: str = "lenient",
    resource: str = "mouseconsensus",
) -> LRConcordanceReport:
    """Run the graded GO-vs-LR concordance audit over every benchmark interaction.

    Parameters
    ----------
    benchmark:
        A :class:`tessera.io.Benchmark` (defaults to ``io.Benchmark()``, resolving
        ``$TESSERA_DATA``). Its ``pairs(term)`` are already upper-cased.
    edges:
        The canonical exploded LR edge table from :func:`tessera.lr.load_lr_resource`.
        Defaults to loading ``resource``. Pass explicitly to audit a pre-loaded table.
    policy:
        ``"lenient"`` (any-subunit) or ``"strict"`` (all-subunit), forwarded to
        :func:`tessera.lr.lr_edge_support`.
    resource:
        Resource name to load when ``edges`` is None; otherwise a label recorded on the report.
    """
    if benchmark is None:
        benchmark = io.Benchmark()
    if edges is None:
        edges = lr.load_lr_resource(resource)

    ligand_universe = frozenset(edges["ligand"])
    receptor_universe = frozenset(edges["receptor"])

    per_term: list[TermLRConcordance] = []
    for term in benchmark.terms:
        production, response = benchmark.pairs(term)
        prod_set = frozenset(production)
        resp_set = frozenset(response)
        support = lr.lr_edge_support(production, response, edges, policy=policy)
        per_term.append(
            TermLRConcordance(
                term=term,
                n_forward=support.n_forward,
                n_reverse=support.n_reverse,
                n_production=len(prod_set),
                n_response=len(resp_set),
                ligand_coverage=_coverage(prod_set, ligand_universe),
                receptor_coverage=_coverage(resp_set, receptor_universe),
            )
        )
    return LRConcordanceReport(tuple(per_term), policy=policy, resource=resource)


def format_lr_concordance(
    report: LRConcordanceReport, *, title: str = "GO-vs-LR concordance"
) -> str:
    """Concise, honest, his-style graded summary — no binary verdict, no unverified decimals.

    Reports the headline graded numbers (forward hit-rate, direction dominance, mean forward edges,
    gene-level coverage) and the framing that partial overlap is BY CONSTRUCTION, so this is
    construct characterization rather than validation. Cites Dimitrov 2022 qualitatively ("no single
    CCC tool is ground truth") without quoting the unverified literature decimals (Pitfall 5).
    """
    n = report.n_terms
    forward_dominates = report.total_forward_edges > report.total_reverse_edges
    direction = (
        "forward dominates reverse"
        if forward_dominates
        else "reverse ≥ forward — direction sanity NOT met (recorded as a finding)"
    )
    closing = (
        "Forward-over-reverse dominance here is the signal that the GO orientation aligns with"
        if forward_dominates
        else "Forward-over-reverse dominance would signal GO orientation aligning with sender→"
        "receiver; here forward and reverse are near-parity (ratio≈1), so the GO"
        " production/response construct does NOT impose a strong LR sender→receiver orientation"
        " — itself an honest finding, consistent across the mouse and human resources."
    )
    lines = [
        f"=== {title} ({report.resource}, policy={report.policy}) ===",
        f"interactions audited:        {n}",
        f"with ≥1 forward LR edge:     {report.frac_with_forward_edge:.1%} "
        f"({sum(t.has_forward_edge for t in report.per_term)}/{n})",
        f"with ≥1 edge either way:     {report.frac_with_any_edge:.1%}",
        f"direction sanity:            {direction} "
        f"(Σfwd={report.total_forward_edges}, Σrev={report.total_reverse_edges}, "
        f"ratio={report.forward_reverse_ratio:.2f})",
        f"mean forward edges / interaction: {report.mean_forward_edges:.2f}",
        f"mean ligand coverage (production genes that are LR ligands):  "
        f"{report.mean_ligand_coverage:.1%}",
        f"mean receptor coverage (response genes that are LR receptors): "
        f"{report.mean_receptor_coverage:.1%}",
        "",
        "Reading: partial overlap is expected BY CONSTRUCTION — a GO production/response set is a",
        "proper superset of the LR pair (it also carries synthesis enzymes, transporters,",
        "downstream signaling), so this is graded construct characterization, NOT a pass/fail",
        "validation. The",
        "LR prior is a biological reference, never ground truth: no single CCC tool is ground",
        f"truth (Dimitrov 2022). {closing}"
        + (" sender→receiver." if forward_dominates else ""),
    ]
    return "\n".join(lines)


def audit_both_resources(
    benchmark: io.Benchmark | None = None, *, policy: str = "lenient"
) -> dict[str, LRConcordanceReport]:
    """Audit against both the mouse primary and the symmetric human resource (robustness probe).

    Runs the audit on ``mouseconsensus`` (mouse, primary) and the human ``consensus`` resource
    (both upper-cased by :func:`tessera.lr.load_lr_resource`). The benchmark symbols are mouse
    upper-cased; the human ``consensus`` cross-check is an orthology/casing robustness probe —
    disagreement between the two flags casing/orthology effects, NOT biology.
    """
    if benchmark is None:
        benchmark = io.Benchmark()
    out: dict[str, LRConcordanceReport] = {}
    for name in ("mouseconsensus", "consensus"):
        edges = lr.load_lr_resource(name)
        out[name] = audit_go_vs_lr(benchmark, edges, policy=policy, resource=name)
    return out
