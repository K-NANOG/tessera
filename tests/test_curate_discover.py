"""Behavior tests for step-1 curation: name-based mediator discovery over GO BP terms.

`discover_terms` reproduces Sun's "string matching search across all GO BP terms": it must
produce a go_ids_dataframe-shaped table and recover high-confidence mediators (cytokine,
cholesterol) with non-empty production/response GO-ID lists. Recall vs the shipped 234-row
table is intentionally imperfect (hand-tuning) and is quantified by the config sweep, so these tests
assert *structure* and *high-confidence membership*, not exact reproduction.
"""

from __future__ import annotations

import pytest

from tessera.curate.discover import (
    _production_mediator,
    _response_mediator,
    discover_terms,
)


@pytest.fixture(scope="module")
def table(go_data_path):
    return discover_terms(data_path=go_data_path)


def test_shape_mirrors_go_ids_dataframe(table):
    assert list(table.columns) == ["Production", "Response"]
    assert table.index.name == "interaction"
    assert len(table) > 0
    # every cell is a non-empty list of GO IDs (both sides populated by construction)
    for col in ("Production", "Response"):
        assert table[col].map(lambda v: isinstance(v, list) and len(v) >= 1).all()
    assert table[col := "Production"].explode().str.match(r"GO:\d{7}").all()


def test_high_confidence_mediators_present(table):
    for mediator in ("cytokine", "cholesterol"):
        assert mediator in table.index, f"{mediator} should be discovered"
        assert table.loc[mediator, "Production"], f"{mediator} has no production GO IDs"
        assert table.loc[mediator, "Response"], f"{mediator} has no response GO IDs"


def test_cytokine_production_terms_recovered(table):
    prod = set(table.loc["cytokine", "Production"])
    # canonical cytokine-production / -secretion BP terms Sun's table also lists
    assert "GO:0001816" in prod  # cytokine production
    assert "GO:0001819" in prod  # positive regulation of cytokine production (regulation strip)
    resp = set(table.loc["cytokine", "Response"])
    assert "GO:0034097" in resp  # response to cytokine


def test_determinism(go_data_path):
    a = discover_terms(data_path=go_data_path)
    b = discover_terms(data_path=go_data_path)
    assert list(a.index) == list(b.index)
    assert a["Production"].tolist() == b["Production"].tolist()
    # GO-ID lists are sorted within each cell
    for cell in a["Production"]:
        assert cell == sorted(cell)


# --- unit tests for the matchers (no GO data needed) --------------------------------------


@pytest.mark.parametrize(
    "name,expected",
    [
        ("cytokine production", "cytokine"),
        ("positive regulation of cytokine production", "cytokine"),
        ("cytokine production involved in immune response", "cytokine"),
        ("cytokine secretion", "cytokine"),
        ("cholesterol biosynthetic process", "cholesterol"),
        ("cholesterol biosynthetic process via desmosterol", "cholesterol"),
        ("calcium ion export", "calcium ion"),
        ("response to cytokine", None),
    ],
)
def test_production_matcher(name, expected):
    assert _production_mediator(name) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("response to cytokine", "cytokine"),
        ("cellular response to cholesterol", "cholesterol"),
        ("Wnt signaling pathway", "wnt"),
        ("cytokine production", None),
    ],
)
def test_response_matcher(name, expected):
    assert _response_mediator(name) == expected
