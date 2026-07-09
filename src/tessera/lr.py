"""Ligand–receptor biological prior (LIANA+ consensus resource) as a gene-set reference scorer.

This module ships the **offline prior-knowledge path only**: load a curated LR resource
(``mouseconsensus`` by default, 3,989 OmniPath-consensus mouse pairs, BSD-3, scverse), explode
multi-subunit complexes to single subunits, upper-case to the benchmark convention, and score a
production/response gene-set pair for forward/reverse edge support. The scientific point is the
*consensus* provenance: "no single CCC tool is ground truth" (Dimitrov 2022), so this is a
biological **reference**, never declared ground truth.

The LR prior is deliberately **not** a :class:`tessera.ces.PerturbationModel`. That Protocol
needs cells/expression; this module has neither. It is a pure scorer over gene sets.

Expression-path APIs are documented (02-RESEARCH.md) and deliberately NOT implemented here, as
they require an expression matrix that belongs to the model-scoring path:
  * consensus ``li.mt.rank_aggregate``, RRA over 5 methods (cellphonedb, connectome, logfc,
    natmi, singlecellsignalr; CellChat is NOT in the default consensus);
  * individual named refs ``li.mt.cellphonedb`` / ``li.mt.cellchat``;
  * spatial ``li.mt.bivariate`` (Moran's R), symmetric/correlation-based → never a CES substitute.

``import liana`` transitively pulls numba/llvmlite (binary wheels, a known NixOS failure mode), so
the import is lazy and guarded: on ImportError the loader falls back to liana's bundled
``omni_resource.csv`` and reproduces the explode semantics with pandas alone.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

_CANON_COLS = ["ligand", "receptor"]


def _explode_csv_fallback(name: str) -> pd.DataFrame:
    """Reproduce ``select_resource`` + ``explode_complexes`` from liana's bundled CSV.

    Used only when ``import liana`` fails (e.g. numba/llvmlite binary-wheel breakage on NixOS).
    The data file ships in the wheel even when the package fails to import, so the resource path
    stays available. Mirrors liana's semantics: filter ``omni_resource.csv`` to the named resource,
    then split both ``_``-joined complex columns into single-subunit rows.
    """
    from importlib.resources import files

    csv = files("liana") / "resource" / "omni_resource.csv"
    with csv.open("rb") as fh:
        omni = pd.read_csv(fh)
    sub = omni.loc[omni["resource"] == name, _CANON_COLS].copy()
    if sub.empty:
        available = sorted(omni["resource"].unique())
        raise ValueError(
            f"resource {name!r} not in bundled omni_resource.csv; available: {available}"
        )
    # explode each side on '_' independently (single-subunit rows), matching explode_complexes
    sub["ligand"] = sub["ligand"].str.split("_")
    sub = sub.explode("ligand")
    sub["receptor"] = sub["receptor"].str.split("_")
    sub = sub.explode("receptor")
    return sub[_CANON_COLS].reset_index(drop=True)


def load_lr_resource(name: str = "mouseconsensus", *, uppercase: bool = True) -> pd.DataFrame:
    """Load a LIANA+ LR resource as a canonical, subunit-exploded edge table.

    Returns a 2-column ``['ligand', 'receptor']`` DataFrame with multi-subunit complexes split to
    single subunits (no ``_`` survives in any cell) and, by default, symbols upper-cased to match
    the benchmark's matching convention (``mouseconsensus`` ships mouse Title-case, ``Apoe``,
    ``Erbb2_Erbb3``, so without upper-casing every concordance silently zeroes).

    Parameters
    ----------
    name:
        Resource name accepted by ``liana`` (default ``"mouseconsensus"``; also ``"consensus"``,
        ``"cellchatdb"``, ``"cellphonedb"``, ...).
    uppercase:
        Upper-case both columns (default True). The benchmark loads every symbol upper-cased.

    Raises
    ------
    ImportError
        If neither ``liana`` nor its bundled resource CSV is importable.
    """
    try:
        import liana as li

        resource = li.rs.select_resource(name)
        exploded = li.rs.explode_complexes(resource)
        out = exploded[_CANON_COLS].copy()
    except ImportError:
        try:
            out = _explode_csv_fallback(name)
        except ImportError as exc:  # liana not installed at all
            raise ImportError(
                "ligand-receptor prior requires liana. Install with: pip install 'tessera[lr]'"
            ) from exc

    if uppercase:
        out["ligand"] = out["ligand"].str.upper()
        out["receptor"] = out["receptor"].str.upper()
    # Canonicalize to an edge SET, not a multiset. explode_complexes lists the same single-subunit
    # (ligand, receptor) edge once per complex that shares the subunit, e.g. (Amh, Amhr2) appears
    # 3× because Amhr2 is a subunit of 3 distinct receptor complexes. Reduced to ['ligand',
    # 'receptor'] those are the same edge. Receptor complexes are larger/more common than ligand
    # complexes, so the redundancy is direction-skewed; leaving it in inflates reverse edge counts
    # and corrupts the forward-vs-reverse direction-sanity signal the concordance audit consumes. Dedup
    # after upper-casing (which can itself merge case-variant rows) yields the canonical edge table.
    return out.drop_duplicates().reset_index(drop=True)


@dataclass(frozen=True)
class LREdgeSupport:
    """Forward/reverse LR edge support for a production/response gene-set pair.

    ``n_forward`` counts resource edges whose ligand is in the production set and receptor in the
    response set (sender→receiver orientation). ``n_reverse`` is the mirror (ligand∈response ∧
    receptor∈production). The forward-vs-reverse asymmetry is the direction-sanity signal the
    concordance audit consumes, a GO production/response pair oriented as sender/receiver
    should show forward dominance.

    ``forward_edges`` / ``reverse_edges`` are the matched ``(ligand, receptor)`` tuples.
    """

    n_forward: int
    n_reverse: int
    forward_edges: tuple[tuple[str, str], ...]
    reverse_edges: tuple[tuple[str, str], ...]


def lr_edge_support(
    production: Iterable[str],
    response: Iterable[str],
    edges: pd.DataFrame,
    *,
    policy: str = "lenient",
) -> LREdgeSupport:
    """Score a production/response gene-set pair for forward/reverse LR edge support.

    Pure and resource-agnostic: callers pass the edge table (from :func:`load_lr_resource`) so the
    scorer stays testable. ``production``/``response`` are iterables of (upper-case) symbols,
    coerced to ``frozenset``.

    Parameters
    ----------
    edges:
        Canonical ``['ligand', 'receptor']`` edge table. May optionally carry
        ``ligand_complex``/``receptor_complex`` columns (the un-exploded complex grouping) for
        strict-policy subunit-completeness checks.
    policy:
        ``"lenient"`` (default) counts an edge if its single ligand/receptor are present, matches
        the graded-concordance framing. ``"strict"`` requires *all* subunits of a complex to be
        present; since :func:`load_lr_resource` already explodes to single subunits, strict and
        lenient diverge only when callers pass un-exploded complex rows (i.e. the ``*_complex``
        columns exist). With a plain exploded table, strict == lenient.
    """
    if policy not in ("lenient", "strict"):
        raise ValueError(f"policy must be 'lenient' or 'strict', got {policy!r}")

    prod = frozenset(production)
    resp = frozenset(response)

    has_complex = "ligand_complex" in edges.columns and "receptor_complex" in edges.columns
    if policy == "strict" and has_complex:
        return _edge_support_strict(prod, resp, edges)

    forward: list[tuple[str, str]] = []
    reverse: list[tuple[str, str]] = []
    for lig, rec in zip(edges["ligand"], edges["receptor"], strict=True):
        if lig in prod and rec in resp:
            forward.append((lig, rec))
        if lig in resp and rec in prod:
            reverse.append((lig, rec))
    return LREdgeSupport(len(forward), len(reverse), tuple(forward), tuple(reverse))


def _all_subunits_in(complex_symbol: str, members: frozenset[str]) -> bool:
    """True if every ``_``-joined subunit of a complex symbol is in ``members``."""
    return all(sub.upper() in members for sub in str(complex_symbol).split("_"))


def _edge_support_strict(
    prod: frozenset[str], resp: frozenset[str], edges: pd.DataFrame
) -> LREdgeSupport:
    """Strict policy: a complex hit requires *all* its subunits present.

    Operates over the original ``ligand_complex``/``receptor_complex`` grouping so a partially
    present complex does not count. Each grouping is reported once (deduplicated).
    """
    forward: list[tuple[str, str]] = []
    reverse: list[tuple[str, str]] = []
    grouped = edges[["ligand_complex", "receptor_complex"]].drop_duplicates()
    for lig_c, rec_c in zip(grouped["ligand_complex"], grouped["receptor_complex"], strict=True):
        if _all_subunits_in(lig_c, prod) and _all_subunits_in(rec_c, resp):
            forward.append((lig_c, rec_c))
        if _all_subunits_in(lig_c, resp) and _all_subunits_in(rec_c, prod):
            reverse.append((lig_c, rec_c))
    return LREdgeSupport(len(forward), len(reverse), tuple(forward), tuple(reverse))
