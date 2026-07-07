"""Mouse GAF parsing into a GO-ID -> annotated-symbol index.

Parses the pinned ``mgi.gaf`` with goatools' :class:`GafReader`, dropping NOT-qualified
(negated) annotations, and indexes each GO ID to the set of ``(symbol, evidence_code)`` it is
annotated with. Symbols are upper-cased to match the benchmark's matching convention and the
loader in :mod:`tessera.io`. Keeping the evidence code in the index lets callers filter by
evidence (e.g. drop ``IEA``) at query time without re-parsing the 0.8M-line GAF.
"""

from __future__ import annotations

import functools
import os

from .godag import resolve_go_data

# GAF qualifier marking a negated annotation ("gene is NOT annotated to this term").
_NEGATION = "NOT"


@functools.cache
def load_annotations(data_path: str | os.PathLike | None = None) -> dict[str, set[tuple[str, str]]]:
    """Index ``mgi.gaf`` as ``{go_id: {(SYMBOL, evidence_code), ...}}``. Cached per path.

    The returned dict is shared (cached); treat it as read-only.
    """
    from goatools.anno.gaf_reader import GafReader

    gaf_path = resolve_go_data(data_path) / "mgi.gaf"
    reader = GafReader(str(gaf_path), godag=None)

    index: dict[str, set[tuple[str, str]]] = {}
    for assoc in reader.associations:
        if _NEGATION in assoc.Qualifier:
            continue
        entry = (assoc.DB_Symbol.upper(), assoc.Evidence_Code)
        index.setdefault(assoc.GO_ID, set()).add(entry)
    return index


def symbols_for(
    go_id: str,
    index: dict[str, set[tuple[str, str]]],
    *,
    evidence_exclude=frozenset(),
) -> set[str]:
    """Upper-cased symbols directly annotated to ``go_id``, minus excluded evidence codes."""
    evidence_exclude = frozenset(evidence_exclude)
    return {
        symbol
        for symbol, evidence in index.get(go_id, ())
        if evidence not in evidence_exclude
    }
