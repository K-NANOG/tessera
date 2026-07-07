"""GO-grounded gene-set curation.

The reusable primitive at the heart of benchmark regeneration: given a GO ID, return the set
of mouse genes annotated to it -- by relation-typed DAG traversal, not term-name matching.
Every benchmark pair is a union of :func:`genes_for_term` over a row's GO IDs.

Configurable on:
  * ``propagate``        -- include relation-typed descendants (default True)
  * ``relations``        -- which relation types to traverse (default is_a only)
  * ``evidence_exclude`` -- GAF evidence codes to drop (default: none -- keep all)

Defaults are the **empirically-locked faithful config** (01-04): is_a-only propagation with all
GAF evidence codes kept (IEA included). This reproduces the shipped 133 pairs at mean Jaccard
0.976 with zero completeness drop-outs. See ``curate/README.md`` for the full sweep + residuals.
"""

from __future__ import annotations

import os

from .annotations import load_annotations, symbols_for
from .godag import DEFAULT_RELATIONS, descendants, load_godag, resolve_go_data

#: Evidence codes excluded by default: none. 01-04 showed the shipped benchmark kept IEA
#: ("inferred from electronic annotation") -- excluding it drops ~4 pairs to the completeness
#: rule and lowers concordance. Pass ``evidence_exclude={"IEA"}`` to restore the stricter policy.
DEFAULT_EVIDENCE_EXCLUDE = frozenset()

__all__ = [
    "genes_for_term",
    "genes_for_terms",
    "descendants",
    "load_godag",
    "load_annotations",
    "resolve_go_data",
    "DEFAULT_RELATIONS",
    "DEFAULT_EVIDENCE_EXCLUDE",
]


def genes_for_term(
    go_id: str,
    *,
    propagate: bool = True,
    relations=DEFAULT_RELATIONS,
    evidence_exclude=DEFAULT_EVIDENCE_EXCLUDE,
    data_path: str | os.PathLike | None = None,
) -> set[str]:
    """Set of upper-cased mouse gene symbols annotated to ``go_id``.

    With ``propagate=True`` (default) the term is expanded to its descendants reachable via
    ``relations`` before unioning annotations; annotations whose evidence code is in
    ``evidence_exclude`` are dropped. An unknown/obsolete id yields an empty set (no raise).
    Deterministic: identical inputs -> identical set.
    """
    index = load_annotations(data_path)
    evidence_exclude = frozenset(evidence_exclude)

    terms = {go_id}
    if propagate:
        terms |= descendants(go_id, relations=relations, data_path=data_path)

    genes: set[str] = set()
    for term in terms:
        genes |= symbols_for(term, index, evidence_exclude=evidence_exclude)
    return genes


def genes_for_terms(go_ids, **opts) -> set[str]:
    """Union of :func:`genes_for_term` over a collection of GO IDs."""
    genes: set[str] = set()
    for go_id in go_ids:
        genes |= genes_for_term(go_id, **opts)
    return genes
