"""Parser/index tests for the mouse-GAF annotation layer (``curate.annotations``).

``load_annotations`` parses ``mgi.gaf`` into ``{go_id: {(SYMBOL, evidence_code)}}`` and
``symbols_for`` queries it with an evidence filter. Two concerns split cleanly:

* ``symbols_for`` is pure set-filtering logic -> unit-tested against a hand-built index
  (no GO data needed, fast, exhaustive on the filter cases).
* ``load_annotations`` is real-parser behavior -> tested against a *crafted minimal GAF* run
  through the real ``GafReader`` (no mocks), asserting the two contracts the index promises:
  NOT-qualified annotations are dropped, and symbols are upper-cased. Plus structural checks
  on the pinned data and the caching guarantee.
"""

from __future__ import annotations

from tessera.curate.annotations import load_annotations, symbols_for

# --- symbols_for: pure filtering logic (no GO data) -------------------------------------

# A hand-built index: one GO term annotated with three symbols across two evidence codes.
_INDEX = {
    "GO:0000001": {("IL6", "IDA"), ("TNF", "IEA"), ("IL6R", "IMP")},
}


def test_symbols_for_returns_all_when_no_filter():
    assert symbols_for("GO:0000001", _INDEX) == {"IL6", "TNF", "IL6R"}


def test_symbols_for_drops_excluded_evidence():
    assert symbols_for("GO:0000001", _INDEX, evidence_exclude={"IEA"}) == {"IL6", "IL6R"}


def test_symbols_for_multiple_excluded_codes():
    assert symbols_for("GO:0000001", _INDEX, evidence_exclude={"IEA", "IMP"}) == {"IL6"}


def test_symbols_for_filter_is_subset_of_unfiltered():
    full = symbols_for("GO:0000001", _INDEX)
    filtered = symbols_for("GO:0000001", _INDEX, evidence_exclude={"IEA"})
    assert filtered <= full


def test_symbols_for_unknown_id_is_empty_no_raise():
    assert symbols_for("GO:9999999", _INDEX) == set()


# --- load_annotations: real GafReader on a crafted minimal GAF --------------------------


def _write_min_gaf(dir_path, rows: list[tuple[str, str, str, str]]) -> None:
    """Write a parseable GAF 2.2 (17 cols) + an empty obo so ``resolve_go_data`` is satisfied.

    Each row is ``(symbol, qualifier, go_id, evidence_code)``; the other 13 columns are filled
    with valid filler. ``GafReader`` requires all 17 tab-separated fields.
    """
    lines = ["!gaf-version: 2.2"]
    for i, (symbol, qualifier, go_id, evidence) in enumerate(rows, start=1):
        fields = [
            "MGI", f"MGI:{i}", symbol, qualifier, go_id, f"PMID:{i}", evidence, "",
            "P", f"name {i}", "", "protein", "taxon:10090", "20200101", "MGI", "", "",
        ]
        lines.append("\t".join(fields))
    (dir_path / "mgi.gaf").write_text("\n".join(lines) + "\n")
    (dir_path / "go-basic.obo").write_text("")  # presence-only; load_annotations passes godag=None


def test_load_annotations_drops_not_qualified(tmp_path):
    # Same gene annotated positively and with NOT to the same term -> NOT row must not survive.
    _write_min_gaf(
        tmp_path,
        [
            ("Keep", "involved_in", "GO:0000001", "IDA"),
            ("Negated", "NOT|involved_in", "GO:0000001", "IDA"),
        ],
    )
    syms = symbols_for("GO:0000001", load_annotations(tmp_path))
    assert "KEEP" in syms
    assert "NEGATED" not in syms, "NOT-qualified annotation leaked into the index"


def test_load_annotations_uppercases_symbols(tmp_path):
    _write_min_gaf(tmp_path, [("mixedCase", "involved_in", "GO:0000002", "IDA")])
    syms = symbols_for("GO:0000002", load_annotations(tmp_path))
    assert syms == {"MIXEDCASE"}


def test_load_annotations_keeps_evidence_for_query_time_filtering(tmp_path):
    _write_min_gaf(
        tmp_path,
        [
            ("Direct", "involved_in", "GO:0000003", "IDA"),
            ("Electronic", "involved_in", "GO:0000003", "IEA"),
        ],
    )
    index = load_annotations(tmp_path)
    # Both kept in the raw index; the IEA one is removable at query time, no re-parse.
    assert symbols_for("GO:0000003", index) == {"DIRECT", "ELECTRONIC"}
    assert symbols_for("GO:0000003", index, evidence_exclude={"IEA"}) == {"DIRECT"}


# --- load_annotations on the pinned data ------------------------------------------------


def test_pinned_index_is_uppercased_and_populated(go_data_path):
    index = load_annotations(go_data_path)
    assert len(index) > 10_000, "expected the full mouse GAF to index thousands of terms"
    # spot a known term and confirm the all-uppercase contract holds for its symbols.
    syms = symbols_for("GO:0001819", index)  # positive regulation of cytokine production
    assert syms and all(s == s.upper() for s in syms)


def test_load_annotations_is_cached(go_data_path):
    # The 15s GAF parse is paid once per path (functools.cache) -> identical object.
    assert load_annotations(go_data_path) is load_annotations(go_data_path)
