"""Loader for CausalInteractionBench.

The benchmark data is not vendored with this package (the upstream repo carries no license).
Point at a local clone via the ``TESSERA_DATA`` environment variable or an explicit path.

Layout expected (from https://github.com/sunericd/CausalInteractionBench)::

    <bench_path>/
        go_ids_dataframe.csv          # interaction name -> GO IDs (provenance)
        pairs/
            production_<term>.csv     # sender-side genes, one symbol per line, no header
            response_<term>.csv       # receiver-side genes, one symbol per line, no header
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import pandas as pd

_ENV_VAR = "TESSERA_DATA"


def resolve_bench_path(bench_path: str | os.PathLike | None = None) -> Path:
    """Resolve the benchmark root from an explicit path or ``$TESSERA_DATA``."""
    raw = bench_path if bench_path is not None else os.environ.get(_ENV_VAR)
    if not raw:
        raise FileNotFoundError(
            "CausalInteractionBench not found. Clone it and set the data path:\n"
            "    git clone https://github.com/sunericd/CausalInteractionBench\n"
            f"    export {_ENV_VAR}=/path/to/CausalInteractionBench\n"
            "or pass bench_path=... explicitly."
        )
    path = Path(raw).expanduser()
    if not (path / "pairs").is_dir():
        raise FileNotFoundError(f"{path!s} does not look like CausalInteractionBench (no pairs/).")
    return path


def _read_gene_list(path: Path, uppercase: bool) -> list[str]:
    """Read a headerless one-symbol-per-line gene CSV into a clean list."""
    genes = [line.strip() for line in path.read_text().splitlines()]
    genes = [g for g in genes if g]  # drop blank lines
    if uppercase:
        genes = [g.upper() for g in genes]
    return genes


def list_terms(bench_path: str | os.PathLike | None = None) -> list[str]:
    """Sorted list of interaction term slugs that have a complete production/response pair."""
    root = resolve_bench_path(bench_path)
    pairs = root / "pairs"
    production = {p.name[len("production_") : -len(".csv")] for p in pairs.glob("production_*.csv")}
    response = {p.name[len("response_") : -len(".csv")] for p in pairs.glob("response_*.csv")}
    return sorted(production & response)


def load_pairs(
    term: str,
    bench_path: str | os.PathLike | None = None,
    uppercase: bool = True,
) -> tuple[list[str], list[str]]:
    """Return ``(production_genes, response_genes)`` for an interaction term.

    Gene symbols are upper-cased by default to match the benchmark's matching convention.
    """
    root = resolve_bench_path(bench_path)
    prod_path = root / "pairs" / f"production_{term}.csv"
    resp_path = root / "pairs" / f"response_{term}.csv"
    if not prod_path.exists() or not resp_path.exists():
        raise KeyError(f"unknown interaction term {term!r} (no production/response pair found)")
    return _read_gene_list(prod_path, uppercase), _read_gene_list(resp_path, uppercase)


def load_go_map(bench_path: str | os.PathLike | None = None) -> pd.DataFrame:
    """Load the interaction -> GO-ID provenance table.

    Returns a frame indexed by interaction name with list-valued ``production``/``response``
    columns of GO IDs.
    """
    root = resolve_bench_path(bench_path)
    df = pd.read_csv(root / "go_ids_dataframe.csv", index_col=0)
    df.index.name = "interaction"

    def _split(cell: object) -> list[str]:
        if pd.isna(cell):
            return []
        return [tok.strip() for tok in str(cell).split(",") if tok.strip()]

    out = pd.DataFrame(index=df.index)
    out["production"] = df["Production"].map(_split)
    out["response"] = df["Response"].map(_split)
    return out


@dataclass(frozen=True)
class Benchmark:
    """Convenience handle over a CausalInteractionBench clone.

    Examples
    --------
    >>> bench = Benchmark()                 # resolves $TESSERA_DATA
    >>> len(bench.terms)
    133
    >>> prod, resp = bench.pairs("cytokine")
    """

    path: Path = None  # type: ignore[assignment]
    uppercase: bool = True

    def __post_init__(self) -> None:
        # resolve lazily but eagerly validate so a bad path fails fast
        object.__setattr__(self, "path", resolve_bench_path(self.path))

    @cached_property
    def terms(self) -> list[str]:
        return list_terms(self.path)

    @cached_property
    def go_map(self) -> pd.DataFrame:
        return load_go_map(self.path)

    def pairs(self, term: str) -> tuple[list[str], list[str]]:
        return load_pairs(term, self.path, uppercase=self.uppercase)
