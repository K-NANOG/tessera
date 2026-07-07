"""The faithfulness proof: concordance of regenerated pairs vs the shipped benchmark.

The shipped 133 production/response gene-set pairs are the ground truth. This module measures
how well a regenerated :class:`~tessera.curate.build.PairTable` reproduces them
(:func:`concordance`) and sweeps the open gene-collection choices -- descendant propagation,
relation set, evidence-code policy -- to pick the configuration that reproduces them best
(:func:`sweep_configs`).

The comparison is held on the *gene-collection* step alone: it consumes the shipped
``go_ids_dataframe.csv`` as input, so discovery (term name-matching) noise cannot confound the
result. We compare GO-ID -> genes, not name -> GO-ID.

Honesty over a forced match: we report per-term Jaccard, exact-match, precision and recall, plus
the worst-discordance terms and the mediators that drop out entirely -- not just a single
headline number (Sun's anti-overclaiming aesthetic).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd

from ..io import list_terms, load_pairs, resolve_bench_path
from .build import build_pairs, term_slug

GeneSets = tuple[frozenset[str], frozenset[str]]  # (production, response)

# --- the config sweep space (artifact-plan Q3) ------------------------------------------

#: Relation sets to traverse downward when ``propagate=True``. "+regulates" pulls all three
#: regulatory relation types present in go-basic (regulates / negatively_ / positively_).
RELATION_SETS: dict[str, frozenset[str]] = {
    "is_a": frozenset({"is_a"}),
    "is_a+part_of": frozenset({"is_a", "part_of"}),
    "is_a+part_of+regulates": frozenset(
        {"is_a", "part_of", "regulates", "negatively_regulates", "positively_regulates"}
    ),
}

#: Evidence-code policies: drop electronically-inferred (IEA) annotations, or keep everything.
EVIDENCE_POLICIES: dict[str, frozenset[str]] = {
    "exclude_IEA": frozenset({"IEA"}),
    "include_IEA": frozenset(),
}


@dataclass(frozen=True)
class CurateConfig:
    """A point in the gene-collection config space."""

    propagate: bool
    relations: frozenset[str]
    evidence_exclude: frozenset[str]
    relations_label: str
    evidence_label: str

    @property
    def label(self) -> str:
        rel = self.relations_label if self.propagate else "no-propagate"
        return f"{rel} / {self.evidence_label}"

    def collect_opts(self, data_path) -> dict:
        return {
            "propagate": self.propagate,
            "relations": self.relations,
            "evidence_exclude": self.evidence_exclude,
            "data_path": data_path,
        }


def iter_configs() -> list[CurateConfig]:
    """Enumerate the sweep configs, de-duping the propagate=False x relations redundancy.

    With ``propagate=False`` no traversal happens, so the relation set is irrelevant -- those
    collapse to one config per evidence policy. Yields 8 configs: 2 (no-propagate) + 6 (3
    relation sets x 2 evidence policies).
    """
    configs: list[CurateConfig] = []
    for ev_label, ev in EVIDENCE_POLICIES.items():
        configs.append(
            CurateConfig(False, frozenset({"is_a"}), ev, "is_a", ev_label)
        )
        for rel_label, rel in RELATION_SETS.items():
            configs.append(CurateConfig(True, rel, ev, rel_label, ev_label))
    return configs


# --- concordance metrics ----------------------------------------------------------------


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    union = a | b
    return 1.0 if not union else len(a & b) / len(union)


def _precision(pred: frozenset[str], truth: frozenset[str]) -> float:
    if not pred:
        return 1.0 if not truth else 0.0
    return len(pred & truth) / len(pred)


def _recall(pred: frozenset[str], truth: frozenset[str]) -> float:
    if not truth:
        return 1.0 if not pred else 0.0
    return len(pred & truth) / len(truth)


@dataclass(frozen=True)
class TermConcordance:
    """Per-mediator agreement between regenerated and shipped gene sets."""

    term: str
    jaccard_prod: float
    jaccard_resp: float
    precision_prod: float
    precision_resp: float
    recall_prod: float
    recall_resp: float
    exact_prod: bool
    exact_resp: bool
    regenerated_complete: bool  # both regenerated sides non-empty

    @property
    def mean_jaccard(self) -> float:
        return (self.jaccard_prod + self.jaccard_resp) / 2

    @property
    def exact_pair(self) -> bool:
        return self.exact_prod and self.exact_resp


@dataclass(frozen=True)
class ConcordanceReport:
    """Aggregate + per-term concordance of a regenerated benchmark vs the shipped pairs."""

    per_term: tuple[TermConcordance, ...]

    @property
    def n_terms(self) -> int:
        return len(self.per_term)

    @property
    def mean_jaccard(self) -> float:
        if not self.per_term:
            return 0.0
        return sum(t.mean_jaccard for t in self.per_term) / self.n_terms

    @property
    def exact_pairs(self) -> int:
        return sum(t.exact_pair for t in self.per_term)

    @property
    def complete(self) -> int:
        """Shipped terms the regeneration produced with both sides non-empty."""
        return sum(t.regenerated_complete for t in self.per_term)

    @property
    def dropped_terms(self) -> list[str]:
        """Shipped terms that lost a side under this config (the completeness drop-outs)."""
        return sorted(t.term for t in self.per_term if not t.regenerated_complete)

    def worst_terms(self, n: int = 10) -> list[TermConcordance]:
        return sorted(self.per_term, key=lambda t: t.mean_jaccard)[:n]


def load_shipped(bench_path: str | os.PathLike | None = None) -> dict[str, GeneSets]:
    """Load the shipped 133 pairs as ``{slug: (production_set, response_set)}`` (upper-cased)."""
    root = resolve_bench_path(bench_path)
    shipped: dict[str, GeneSets] = {}
    for term in list_terms(root):
        prod, resp = load_pairs(term, root, uppercase=True)
        shipped[term] = (frozenset(prod), frozenset(resp))
    return shipped


def _as_slug_sets(pairs) -> dict[str, GeneSets]:
    """Coerce a regenerated PairTable / shipped dict to ``{slug: (frozenset, frozenset)}``."""
    out: dict[str, GeneSets] = {}
    for name, (prod, resp) in pairs.items():
        out[term_slug(name)] = (frozenset(prod), frozenset(resp))
    return out


def concordance(regenerated, shipped) -> ConcordanceReport:
    """Compare a regenerated PairTable against the shipped pairs, per term and overall.

    ``regenerated`` is a :class:`~tessera.curate.build.PairTable`
    (``{mediator_name: (prod_genes, resp_genes)}``). ``shipped`` is either a bench-path (or
    ``None`` to resolve ``$TESSERA_DATA``) or a pre-loaded ``{slug: (set, set)}`` dict.

    Concordance is measured over the **shipped** terms (the ground-truth 133): a shipped term
    the regeneration failed to produce contributes empty regenerated sets (Jaccard 0), so
    drop-outs are penalized honestly rather than silently excluded.
    """
    if isinstance(shipped, (str, os.PathLike)) or shipped is None:
        shipped = load_shipped(shipped)
    regen = _as_slug_sets(regenerated)

    per_term: list[TermConcordance] = []
    for term, (s_prod, s_resp) in shipped.items():
        r_prod, r_resp = regen.get(term, (frozenset(), frozenset()))
        per_term.append(
            TermConcordance(
                term=term,
                jaccard_prod=_jaccard(r_prod, s_prod),
                jaccard_resp=_jaccard(r_resp, s_resp),
                precision_prod=_precision(r_prod, s_prod),
                precision_resp=_precision(r_resp, s_resp),
                recall_prod=_recall(r_prod, s_prod),
                recall_resp=_recall(r_resp, s_resp),
                exact_prod=(r_prod == s_prod),
                exact_resp=(r_resp == s_resp),
                regenerated_complete=bool(r_prod and r_resp),
            )
        )
    return ConcordanceReport(per_term=tuple(per_term))


# --- the sweep --------------------------------------------------------------------------


def sweep_configs(
    go_id_table,
    bench_path: str | os.PathLike | None = None,
    *,
    data_path: str | os.PathLike | None = None,
) -> tuple[pd.DataFrame, dict[str, ConcordanceReport]]:
    """Build every config off ``go_id_table`` and rank by mean Jaccard vs the shipped pairs.

    Returns ``(ranked_table, reports)``: a DataFrame sorted by descending mean Jaccard (one row
    per config) and the per-config :class:`ConcordanceReport` keyed by config label, so the
    caller can drill into the winner's per-term residuals.
    """
    shipped = load_shipped(bench_path)
    rows: list[dict] = []
    reports: dict[str, ConcordanceReport] = {}
    for cfg in iter_configs():
        pairs = build_pairs(go_id_table, **cfg.collect_opts(data_path))
        rep = concordance(pairs, shipped)
        reports[cfg.label] = rep
        rows.append(
            {
                "config": cfg.label,
                "propagate": cfg.propagate,
                "relations": cfg.relations_label if cfg.propagate else "-",
                "evidence": cfg.evidence_label,
                "mean_jaccard": round(rep.mean_jaccard, 4),
                "exact_pairs": rep.exact_pairs,
                "complete": rep.complete,
                "n_terms": rep.n_terms,
            }
        )
    table = (
        pd.DataFrame(rows)
        .sort_values(["mean_jaccard", "exact_pairs"], ascending=False)
        .reset_index(drop=True)
    )
    return table, reports


def format_sweep_report(table: pd.DataFrame, reports: dict[str, ConcordanceReport]) -> str:
    """Human-readable sweep report: ranked config table + the winner's worst-discordance terms."""
    best_label = table.iloc[0]["config"]
    best = reports[best_label]
    lines = [
        "=== config sweep (ranked by mean Jaccard vs shipped 133) ===",
        table.to_string(index=False),
        "",
        f"WINNER: {best_label}",
        f"  mean Jaccard = {best.mean_jaccard:.4f}  |  exact = {best.exact_pairs}/{best.n_terms}"
        f"  |  complete = {best.complete}/{best.n_terms}",
        f"  dropped (lost a side): {len(best.dropped_terms)}"
        f" -> {', '.join(best.dropped_terms) or 'none'}",
        "",
        "worst-discordance terms (winner):",
    ]
    for t in best.worst_terms(10):
        lines.append(
            f"  {t.term:<32} prodJ={t.jaccard_prod:.2f} respJ={t.jaccard_resp:.2f}"
            f" (P/R prod {t.precision_prod:.2f}/{t.recall_prod:.2f},"
            f" resp {t.precision_resp:.2f}/{t.recall_resp:.2f})"
        )
    return "\n".join(lines)
