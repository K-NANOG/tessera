"""Step 2 of curation: build sender/receiver gene lists from the GO-ID table.

Composes the collection primitive. For each mediator the **sender** gene list is the union of
:func:`tessera.curate.genes_for_terms` over the mediator's *production* GO IDs; the
**receiver** list is the union over its *response* GO IDs. Genes are upper-cased, de-duped,
and sorted, matching both the collection primitive and the harness convention
(:func:`tessera.io.load_pairs` upper-cases on read, so this is byte-faithful at the
comparison layer; shipped files carry MGI-native casing).

The GO-ID table is consumed in any of three shapes, so gene-list regeneration is validatable
independently of discovery:
  * a path to a ``go_ids_dataframe.csv``-shaped file,
  * a :class:`~pandas.DataFrame` from :func:`tessera.curate.discover.discover_terms`
    (``Production`` / ``Response`` columns, list- or comma-string-valued),
  * a :class:`~pandas.DataFrame` from :func:`tessera.io.load_go_map`
    (``production`` / ``response`` columns).

:func:`write_pairs` emits the benchmark's headerless one-symbol-per-line files
(``production_<slug>.csv`` / ``response_<slug>.csv``), writing only mediators with a non-empty
list on **both** sides, Sun's ">=1 gene in sender and >=1 in receiver" completeness rule.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

from . import genes_for_terms

#: Mediator name -> (production_gene_list, response_gene_list).
PairTable = dict[str, tuple[list[str], list[str]]]


def term_slug(name: str) -> str:
    """Filesystem slug for a mediator name, matching the shipped ``pairs/`` filenames.

    Lower-cases and collapses every run of non-alphanumeric characters to a single
    underscore: ``"chemokine (c-c motif) ligand 5"`` -> ``"chemokine_c_c_motif_ligand_5"``,
    ``"amino acid"`` -> ``"amino_acid"``.
    """
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def _cell_to_ids(cell: object) -> list[str]:
    """Coerce a GO-ID-table cell (list, comma-string, or NaN) to a list of GO IDs."""
    if isinstance(cell, (list, tuple)):
        return [str(t).strip() for t in cell if str(t).strip()]
    if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
        return []
    return [tok.strip() for tok in str(cell).split(",") if tok.strip()]


def normalize_go_id_table(go_id_table) -> dict[str, tuple[list[str], list[str]]]:
    """Normalize any accepted GO-ID-table shape to ``{mediator: (prod_ids, resp_ids)}``."""
    if isinstance(go_id_table, (str, os.PathLike, Path)):
        go_id_table = pd.read_csv(go_id_table, index_col=0)
    if not isinstance(go_id_table, pd.DataFrame):
        raise TypeError(f"go_id_table must be a path or DataFrame, got {type(go_id_table)!r}")

    cols = {c.lower(): c for c in go_id_table.columns}
    try:
        prod_col, resp_col = cols["production"], cols["response"]
    except KeyError as exc:
        raise ValueError(
            f"go_id_table needs Production/Response columns, has {list(go_id_table.columns)}"
        ) from exc

    return {
        str(name): (_cell_to_ids(prod), _cell_to_ids(resp))
        for name, prod, resp in zip(
            go_id_table.index, go_id_table[prod_col], go_id_table[resp_col], strict=True
        )
    }


def build_pairs(go_id_table, **collect_opts) -> PairTable:
    """Resolve every mediator's GO IDs to (sender, receiver) gene lists.

    ``collect_opts`` are forwarded verbatim to :func:`tessera.curate.genes_for_terms`
    (``propagate`` / ``relations`` / ``evidence_exclude`` / ``data_path``), so the config sweep can vary
    them. Returned lists are upper-cased, de-duped, and sorted; a mediator with no genes on a
    side gets an empty list (filtered at write time, not here).
    """
    table = normalize_go_id_table(go_id_table)
    return {
        name: (
            sorted(genes_for_terms(prod_ids, **collect_opts)),
            sorted(genes_for_terms(resp_ids, **collect_opts)),
        )
        for name, (prod_ids, resp_ids) in table.items()
    }


def write_pairs(
    pairs: PairTable, out_dir: str | os.PathLike, *, require_both: bool = True
) -> list[str]:
    """Write ``pairs/{production,response}_<slug>.csv`` files; return the slugs written.

    Headerless, one symbol per line (the shipped format). With ``require_both`` (default) a
    mediator is written only when both its sender and receiver lists are non-empty, the
    benchmark's pair-completeness rule, which reduces the GO-ID table to the shipped pair set.
    """
    pairs_dir = Path(out_dir) / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    for name, (prod, resp) in pairs.items():
        if require_both and (not prod or not resp):
            continue
        slug = term_slug(name)
        _write_lines(pairs_dir / f"production_{slug}.csv", prod)
        _write_lines(pairs_dir / f"response_{slug}.csv", resp)
        written.append(slug)
    return sorted(written)


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("".join(f"{line}\n" for line in lines))
