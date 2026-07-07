"""Behavior tests for step 2 of curation: GO-ID table -> sender/receiver gene lists.

Heavy gene-collection tests run on a single high-confidence mediator (cytokine) to keep the
suite fast; the full 234-mediator regeneration is exercised by the CLI / 01-04.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tessera.curate.build import (
    build_pairs,
    normalize_go_id_table,
    term_slug,
    write_pairs,
)

CYTOKINE_PROD = [
    "GO:0001816", "GO:0001817", "GO:0001818", "GO:0001819", "GO:0042107", "GO:0042108",
]
CYTOKINE_RESP = ["GO:0034097"]


# --- pure helpers (no GO data) ----------------------------------------------------------


def test_term_slug_matches_shipped_filenames():
    assert term_slug("amino acid") == "amino_acid"
    assert term_slug("chemokine (c-c motif) ligand 5") == "chemokine_c_c_motif_ligand_5"
    assert term_slug("nitric oxide") == "nitric_oxide"


def test_normalize_accepts_list_and_comma_string_columns():
    # discover_terms shape (Production/Response, list-valued)
    df_list = pd.DataFrame(
        {"Production": [["GO:1", "GO:2"]], "Response": [["GO:3"]]},
        index=pd.Index(["x"], name="interaction"),
    )
    # load_go_map / shipped-csv shape (comma strings, lower-case columns)
    df_str = pd.DataFrame(
        {"production": ["GO:1, GO:2"], "response": ["GO:3"]},
        index=pd.Index(["x"], name="interaction"),
    )
    assert normalize_go_id_table(df_list) == normalize_go_id_table(df_str)
    assert normalize_go_id_table(df_list)["x"] == (["GO:1", "GO:2"], ["GO:3"])


def test_normalize_treats_nan_as_empty():
    df = pd.DataFrame(
        {"Production": [float("nan")], "Response": [["GO:3"]]},
        index=pd.Index(["x"]),
    )
    assert normalize_go_id_table(df)["x"] == ([], ["GO:3"])


def test_write_pairs_emits_headerless_one_symbol_per_line(tmp_path):
    pairs = {"foo bar": (["IL6", "TNF"], ["IL6R"]), "empty": ([], ["X"])}
    written = write_pairs(pairs, tmp_path)
    assert written == ["foo_bar"]  # 'empty' dropped: require_both
    prod = (tmp_path / "pairs" / "production_foo_bar.csv").read_text()
    resp = (tmp_path / "pairs" / "response_foo_bar.csv").read_text()
    assert prod == "IL6\nTNF\n"
    assert resp == "IL6R\n"
    assert not (tmp_path / "pairs" / "production_empty.csv").exists()


def test_write_pairs_require_both_false_writes_empty_side(tmp_path):
    write_pairs({"m": ([], ["X"])}, tmp_path, require_both=False)
    assert (tmp_path / "pairs" / "production_m.csv").read_text() == ""
    assert (tmp_path / "pairs" / "response_m.csv").read_text() == "X\n"


# --- gene collection (needs pinned GO data) ---------------------------------------------


@pytest.fixture(scope="module")
def cytokine_pairs(go_data_path):
    table = pd.DataFrame(
        {"Production": [CYTOKINE_PROD], "Response": [CYTOKINE_RESP]},
        index=pd.Index(["cytokine"], name="interaction"),
    )
    return build_pairs(table, data_path=go_data_path)


def test_build_pairs_yields_nonempty_both_sides(cytokine_pairs):
    prod, resp = cytokine_pairs["cytokine"]
    assert prod, "sender list must be non-empty"
    assert resp, "receiver list must be non-empty"


def test_build_pairs_uppercased_sorted_deduped(cytokine_pairs):
    for genes in cytokine_pairs["cytokine"]:
        assert genes == sorted(set(genes)), "lists must be sorted + de-duped"
        assert all(g == g.upper() for g in genes), "symbols must be upper-cased"


def test_build_pairs_overlaps_shipped_production(cytokine_pairs, bench_path):
    from tessera.io import load_pairs

    regen_prod = set(cytokine_pairs["cytokine"][0])
    shipped_prod, _ = load_pairs("cytokine", bench_path)  # uppercased on read
    shipped_prod = set(shipped_prod)
    overlap = len(regen_prod & shipped_prod) / len(shipped_prod)
    assert overlap >= 0.9, f"cytokine production overlap {overlap:.3f} < 0.9"


def test_build_pairs_accepts_shipped_csv_path(go_data_path, bench_path):
    csv = Path(bench_path) / "go_ids_dataframe.csv"
    # subset to one row to stay fast: read, slice, rebuild a 1-row frame
    df = pd.read_csv(csv, index_col=0).loc[["cytokine"]]
    pairs = build_pairs(df, data_path=go_data_path)
    assert pairs["cytokine"][0] and pairs["cytokine"][1]
