"""End-to-end tests for the ``tessera-curate`` CLI (``curate.__main__``).

The CLI is the user-facing regeneration entry point and was previously untested. These exercise
it by calling ``main(argv)`` in-process (no subprocess needed, it returns an int and writes
files), covering: both source modes (``--from-table`` / ``--discover``), the collection-knob
flags that the config sweep varies, the completeness filter, output layout, and argparse validation
of the mutually-exclusive required source group. Pure helpers (``_parse_set``,
``_write_go_id_table``) are unit-tested without GO data.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tessera.curate.__main__ import _build_parser, _parse_set, _write_go_id_table, main

# --- pure helpers (no GO data) ----------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ("none", frozenset()),
        ("", frozenset()),
        ("  ", frozenset()),
        (None, frozenset()),
        ("is_a", frozenset({"is_a"})),
        ("is_a, part_of", frozenset({"is_a", "part_of"})),
        ("is_a,part_of, regulates", frozenset({"is_a", "part_of", "regulates"})),
        ("IEA", frozenset({"IEA"})),
    ],
)
def test_parse_set(value, expected):
    assert _parse_set(value) == expected


def test_write_go_id_table_roundtrips_to_shipped_shape(tmp_path):
    table = {
        "cytokine": (["GO:0001816", "GO:0001819"], ["GO:0034097"]),
        "empty_prod": ([], ["GO:0000001"]),
    }
    out = tmp_path / "go_ids_dataframe.csv"
    _write_go_id_table(table, out)

    df = pd.read_csv(out, index_col=0)
    assert list(df.columns) == ["Production", "Response"]
    assert df.index.name == "interaction"
    assert df.loc["cytokine", "Production"] == "GO:0001816, GO:0001819"
    assert df.loc["cytokine", "Response"] == "GO:0034097"
    # an empty side serializes to the empty string (not the literal "nan").
    raw = pd.read_csv(out, index_col=0, keep_default_na=False)
    assert raw.loc["empty_prod", "Production"] == ""


# --- argparse validation (no GO data) ---------------------------------------------------


def test_source_group_is_mutually_exclusive():
    with pytest.raises(SystemExit) as exc:
        _build_parser().parse_args(["--from-table", "x.csv", "--discover", "--out", "o"])
    assert exc.value.code == 2


def test_source_group_is_required():
    with pytest.raises(SystemExit) as exc:
        _build_parser().parse_args(["--out", "o"])
    assert exc.value.code == 2


def test_out_is_required():
    with pytest.raises(SystemExit) as exc:
        _build_parser().parse_args(["--discover"])
    assert exc.value.code == 2


# --- end-to-end (needs pinned GO data + shipped benchmark) ------------------------------


@pytest.fixture
def two_row_table(bench_path, tmp_path):
    """A fast 2-mediator slice of the shipped GO-ID table, written to a temp CSV."""
    full = pd.read_csv(f"{bench_path}/go_ids_dataframe.csv", index_col=0)
    df = full.loc[["cytokine", "cholesterol"]]
    path = tmp_path / "subset.csv"
    df.to_csv(path)
    return path


def _pair_files(out_dir):
    return sorted(p.name for p in (out_dir / "pairs").glob("*.csv"))


def test_from_table_regenerates_pairs_and_table(go_data_path, two_row_table, tmp_path):
    out = tmp_path / "out"
    rc = main(["--from-table", str(two_row_table), "--out", str(out), "--data-path", go_data_path])

    assert rc == 0
    assert (out / "go_ids_dataframe.csv").is_file()
    assert _pair_files(out) == [
        "production_cholesterol.csv",
        "production_cytokine.csv",
        "response_cholesterol.csv",
        "response_cytokine.csv",
    ]
    # headerless one-symbol-per-line, sorted, non-empty.
    lines = (out / "pairs" / "production_cytokine.csv").read_text().splitlines()
    assert lines and lines == sorted(lines)
    assert "IL6" in lines


def test_from_table_no_propagate_shrinks_gene_sets(go_data_path, two_row_table, tmp_path):
    # --no-propagate collects only directly-annotated genes -> a subset of the propagated run.
    out_prop, out_flat = tmp_path / "prop", tmp_path / "flat"
    main(["--from-table", str(two_row_table), "--out", str(out_prop), "--data-path", go_data_path])
    main([
        "--from-table", str(two_row_table), "--out", str(out_flat),
        "--data-path", go_data_path, "--no-propagate",
    ])

    prop = set((out_prop / "pairs" / "production_cytokine.csv").read_text().split())
    flat = set((out_flat / "pairs" / "production_cytokine.csv").read_text().split())
    assert flat < prop, "no-propagate should yield a strict subset of the propagated genes"


def test_keep_incomplete_writes_one_sided_mediators(go_data_path, tmp_path):
    # A mediator whose response GO IDs resolve to no genes: dropped by default, kept with flag.
    table = pd.DataFrame(
        {"Production": ["GO:0001816"], "Response": ["GO:9999999"]},  # response id -> no genes
        index=pd.Index(["lonely"], name="interaction"),
    )
    csv = tmp_path / "lonely.csv"
    table.to_csv(csv)

    out_default, out_keep = tmp_path / "default", tmp_path / "keep"
    main(["--from-table", str(csv), "--out", str(out_default), "--data-path", go_data_path])
    main([
        "--from-table", str(csv), "--out", str(out_keep),
        "--data-path", go_data_path, "--keep-incomplete",
    ])

    assert _pair_files(out_default) == []  # dropped: response side empty
    assert (out_keep / "pairs" / "production_lonely.csv").read_text().strip(), "prod side has genes"
    assert (out_keep / "pairs" / "response_lonely.csv").read_text() == ""  # empty side written


def test_discover_mode_runs_full_two_step(go_data_path, tmp_path):
    # The only end-to-end exercise of name-discovery -> build through the CLI. Index is
    # session-cached by earlier tests, so the marginal cost here is the traversal, not the parse.
    out = tmp_path / "disc"
    rc = main(["--discover", "--out", str(out), "--data-path", go_data_path])

    assert rc == 0
    assert (out / "go_ids_dataframe.csv").is_file()
    files = _pair_files(out)
    assert files, "discovery should regenerate at least some complete pairs"
    # every written mediator is complete: a production_ file iff a matching response_ file.
    prod = {f[len("production_"):] for f in files if f.startswith("production_")}
    resp = {f[len("response_"):] for f in files if f.startswith("response_")}
    assert prod == resp, "every complete pair must have both sides written"
