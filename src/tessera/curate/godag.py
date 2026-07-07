"""GO DAG loading and relation-typed descendant collection.

The benchmark grounds each interaction in GO IDs. To recover *all* genes annotated to a term
we must walk to its more-specific descendants over a chosen set of relation types (is_a +
part_of by default). This is done explicitly here -- NOT via goatools `propagate_counts`,
which is an enrichment-counting facility with different semantics (see PROJECT.md Q3 caveat).

GO data (`go-basic.obo`, `mgi.gaf`) is resolved from ``$TESSERA_GO_DATA`` (default
``data/go``), mirroring the resolution style of :mod:`tessera.io`.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

_ENV_VAR = "TESSERA_GO_DATA"
_DEFAULT_DIR = "data/go"

#: Relation types traversed downward by default. ``is_a`` is the subsumption backbone.
#: 01-04 settled this empirically: ``is_a`` *alone* reproduces the shipped 133 best (mean
#: Jaccard 0.976); adding ``part_of`` over-propagates and lowers concordance. ``part_of`` (and
#: ``regulates``) remain available via the ``relations`` argument for callers who want them.
DEFAULT_RELATIONS = frozenset({"is_a"})


def resolve_go_data(data_path: str | os.PathLike | None = None) -> Path:
    """Resolve the GO data directory from an explicit path or ``$TESSERA_GO_DATA``."""
    raw = data_path if data_path is not None else os.environ.get(_ENV_VAR, _DEFAULT_DIR)
    path = Path(raw).expanduser()
    obo = path / "go-basic.obo"
    gaf = path / "mgi.gaf"
    if not obo.is_file() or not gaf.is_file():
        raise FileNotFoundError(
            f"{path!s} does not hold the pinned GO inputs (go-basic.obo + mgi.gaf).\n"
            f"Set {_ENV_VAR} or pass data_path=... (see data/go/SOURCES.md to reproduce)."
        )
    return path


@functools.cache
def load_godag(data_path: str | os.PathLike | None = None):
    """Load ``go-basic.obo`` with relationship attributes. Cached per resolved path."""
    from goatools.obo_parser import GODag

    obo = resolve_go_data(data_path) / "go-basic.obo"
    return GODag(str(obo), optional_attrs={"relationship"}, prt=None)


def descendants(
    go_id: str,
    *,
    relations=DEFAULT_RELATIONS,
    godag=None,
    data_path: str | os.PathLike | None = None,
) -> set[str]:
    """Collect GO IDs more specific than ``go_id`` over the chosen relation types.

    Traverses *downward*: ``is_a`` via each term's children, every other relation ``r`` via
    the reverse map ``relationship_rev[r]`` (terms that point at this term through ``r``).
    Returns an empty set for an unknown/obsolete id -- never raises.
    """
    dag = godag if godag is not None else load_godag(data_path)
    if go_id not in dag:
        return set()
    relations = frozenset(relations)
    walk_isa = "is_a" in relations
    other = relations - {"is_a"}

    # Seed `seen` with the source so a regulatory cycle (regulates relations can be cyclic in
    # GO, unlike is_a/part_of) can never leak the start node back into its own descendant set.
    start = dag[go_id].id
    seen: set[str] = {start}
    stack = [dag[go_id]]
    while stack:
        term = stack.pop()
        neighbors = list(term.children) if walk_isa else []
        rev = getattr(term, "relationship_rev", {})
        for rel in other:
            neighbors.extend(rev.get(rel, ()))
        for child in neighbors:
            if child.id not in seen:
                seen.add(child.id)
                stack.append(child)
    seen.discard(start)
    return seen
