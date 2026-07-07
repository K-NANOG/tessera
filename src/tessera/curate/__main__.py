"""``tessera-curate`` -- regenerate CausalInteractionBench from pinned obo+gaf.

Two modes:
  * ``--from-table go_ids_dataframe.csv`` -- gene-lists only: take the shipped GO-ID table and
    rebuild every ``pairs/*.csv`` (validates the gene-collection step independently of discovery).
  * ``--discover`` -- full two-step: rediscover mediator terms by GO BP name matching, then
    build their gene lists.

The 01-02 collection knobs (``--no-propagate`` / ``--relations`` / ``--evidence-exclude``) are
exposed as flags so 01-04 can sweep them for the faithfulness proof. Output mirrors the shipped
layout: ``<out>/go_ids_dataframe.csv`` + ``<out>/pairs/{production,response}_<slug>.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .build import build_pairs, normalize_go_id_table, write_pairs
from .discover import discover_terms


def _parse_set(value: str | None) -> frozenset[str]:
    """Comma-separated flag value -> frozenset; empty/``"none"`` -> empty set."""
    if value is None or value.strip().lower() in ("", "none"):
        return frozenset()
    return frozenset(tok.strip() for tok in value.split(",") if tok.strip())


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tessera-curate",
        description="Regenerate CausalInteractionBench (GO-ID table + pair files) from GO data.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--from-table", metavar="CSV", help="rebuild gene lists from a GO-ID table")
    src.add_argument(
        "--discover", action="store_true", help="rediscover mediator terms by GO BP name matching"
    )
    p.add_argument("--out", required=True, metavar="DIR", help="output directory")
    p.add_argument("--data-path", metavar="DIR", help="GO data dir (else $TESSERA_GO_DATA)")
    # 01-02 collection knobs (defaults = the faithful curation settings).
    p.add_argument("--no-propagate", action="store_true", help="do not traverse to descendants")
    p.add_argument(
        "--relations",
        default="is_a",
        help="relation types to traverse (comma list; locked default: is_a)",
    )
    p.add_argument(
        "--evidence-exclude",
        default="none",
        help="GAF evidence codes to drop (comma list; locked default: none -- keep all incl. IEA)",
    )
    p.add_argument(
        "--keep-incomplete",
        action="store_true",
        help="write pairs even when one side is empty (default: both sides required)",
    )
    return p


def _write_go_id_table(table: dict[str, tuple[list[str], list[str]]], path: Path) -> None:
    """Serialize the normalized table to the shipped ``go_ids_dataframe.csv`` shape."""
    frame = pd.DataFrame(
        {
            "Production": [", ".join(prod) for prod, _ in table.values()],
            "Response": [", ".join(resp) for _, resp in table.values()],
        },
        index=pd.Index(list(table), name="interaction"),
    )
    frame.to_csv(path)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    collect_opts = {
        "propagate": not args.no_propagate,
        "relations": _parse_set(args.relations),
        "evidence_exclude": _parse_set(args.evidence_exclude),
        "data_path": args.data_path,
    }

    if args.discover:
        print("discovering mediator terms by GO BP name matching ...", file=sys.stderr)
        table_df = discover_terms(data_path=args.data_path)
    else:
        table_df = pd.read_csv(args.from_table, index_col=0)

    table = normalize_go_id_table(table_df)
    print(f"{len(table)} mediators in GO-ID table; collecting genes ...", file=sys.stderr)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _write_go_id_table(table, out / "go_ids_dataframe.csv")

    pairs = build_pairs(table_df, **collect_opts)
    written = write_pairs(pairs, out, require_both=not args.keep_incomplete)

    n_files = len(written) * 2
    print(
        f"wrote {len(written)} complete mediator pairs ({n_files} files) to {out / 'pairs'}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
