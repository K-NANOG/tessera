"""Step 1 of curation: discover mediator terms by GO BP name string-matching.

Sun's procedure (SpatialProp Methods): *"We autonomously discovered key interaction terms by
performing a string matching search across all Gene Ontology Biological Process (GO BP)
terms."* For a mediator ``X``, the **sender** (production) side collects GO BP terms for the
*production, synthesis, secretion, and export* of ``X``; the **receiver** (response) side
collects terms for the *response, signaling, activity, and receptor binding* of ``X``. A
mediator is kept iff it has at least one GO BP term on each side.

String matching is the *correct* tool **here**, this is term discovery over human-written GO
names. It is the downstream gene-collection step (:mod:`tessera.curate` ``genes_for_term``)
that must avoid name matching and instead traverse the relation-typed DAG.

The output mirrors the shipped ``go_ids_dataframe.csv``: a frame indexed by mediator name with
list-valued ``Production`` / ``Response`` columns of GO IDs. Recall will not be identical to
the shipped table, the authors hand-tuned the mediator list, and the config sweep quantifies the
overlap. What this module guarantees is a principled, documented, reproducible matcher.
"""

from __future__ import annotations

import os
import re

import pandas as pd

from .godag import load_godag

# --- name normalization -------------------------------------------------------------------

# Regulation wrappers GO layers on top of a base process; we strip them so
# "positive regulation of cytokine production" reduces to "cytokine production".
_REGULATION = re.compile(r"^(?:(?:positive|negative) )?regulation of ")
# Specificity / context suffixes that hang off a base process name.
_VIA = re.compile(r" via .+$")
_INVOLVED = re.compile(r" involved in .+$")
# "cellular response to X" -> "response to X"
_CELLULAR = re.compile(r"^cellular ")


def _strip_regulation(name: str) -> str:
    prev = None
    while prev != name:
        prev = name
        name = _REGULATION.sub("", name)
    return name


# --- side matchers ------------------------------------------------------------------------

# Production-side heads: "<X> production", "<X> biosynthetic process", "<X> secretion", ...
_PROD_SUFFIX = re.compile(
    r"^(?P<x>.+?) (?:production|biosynthetic process|biosynthesis|synthesis|secretion|export)$"
)
# ... and the prepositional form "secretion of <X>", "biosynthesis of <X>".
_PROD_OF = re.compile(
    r"^(?:production|biosynthetic process|biosynthesis|synthesis|secretion|export) of (?P<x>.+)$"
)

# Response-side heads. "response to <X>" dominates the BP namespace; signaling-pathway terms
# are BP too. "<X> activity" / "<X> receptor binding" are molecular_function and so are inert
# under the BP-only restriction, but are kept for completeness / faithfulness to Sun's text.
_RESP_TO = re.compile(r"^response to (?P<x>.+)$")
_RESP_SUFFIX = re.compile(
    r"^(?P<x>.+?) (?:(?:mediated )?signaling pathway|receptor binding|receptor activity|activity)$"
)


def _mediator(raw: str) -> str | None:
    """Normalize a captured mediator phrase, or ``None`` if it is empty/degenerate."""
    x = re.sub(r"\s+", " ", raw).strip().lower()
    return x or None


def _production_mediator(name: str) -> str | None:
    name = _strip_regulation(name)
    name = _INVOLVED.sub("", name)
    name = _VIA.sub("", name)
    for pat in (_PROD_SUFFIX, _PROD_OF):
        m = pat.match(name)
        if m:
            return _mediator(m.group("x"))
    return None


def _response_mediator(name: str) -> str | None:
    name = _strip_regulation(name)
    name = _CELLULAR.sub("", name)
    name = _INVOLVED.sub("", name)
    for pat in (_RESP_TO, _RESP_SUFFIX):
        m = pat.match(name)
        if m:
            return _mediator(m.group("x"))
    return None


# --- discovery ----------------------------------------------------------------------------


def discover_terms(godag=None, *, data_path: str | os.PathLike | None = None) -> pd.DataFrame:
    """Discover mediator terms by string-matching GO BP term names.

    Scans every ``biological_process`` term, assigning its GO ID to a mediator's production
    and/or response bucket per the matchers above. Returns a frame indexed by mediator name
    (lower-cased, as in the shipped table) with list-valued ``Production`` / ``Response``
    columns of sorted GO IDs, restricted to mediators that have **both** sides non-empty
    (Sun's "iterated for all X with >=1 GO BP term in sender and >=1 in receiver").

    Deterministic: GO IDs within each cell are sorted; the index is sorted by mediator name.
    """
    dag = godag if godag is not None else load_godag(data_path)

    production: dict[str, set[str]] = {}
    response: dict[str, set[str]] = {}
    for go_id, term in dag.items():
        if getattr(term, "namespace", None) != "biological_process":
            continue
        # GODag keys alt_ids onto the primary term; index under the term's own id only.
        if term.id != go_id:
            continue
        name = term.name
        x = _production_mediator(name)
        if x is not None:
            production.setdefault(x, set()).add(term.id)
        x = _response_mediator(name)
        if x is not None:
            response.setdefault(x, set()).add(term.id)

    mediators = sorted(production.keys() & response.keys())
    rows = {
        "Production": [sorted(production[x]) for x in mediators],
        "Response": [sorted(response[x]) for x in mediators],
    }
    frame = pd.DataFrame(rows, index=pd.Index(mediators, name="interaction"))
    return frame
