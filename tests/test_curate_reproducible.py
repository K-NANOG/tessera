"""Deterministic-regeneration proof: the locked default config rebuilds byte-identically.

Regenerating the benchmark twice from the same pinned obo+gaf must produce byte-identical pair
files (sorted, deterministic). This is the reproducibility half of the faithfulness proof: a
third party with the pinned inputs gets exactly our gene lists, every time.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tessera.curate import DEFAULT_EVIDENCE_EXCLUDE, DEFAULT_RELATIONS
from tessera.curate.build import build_pairs, write_pairs


def test_locked_defaults_are_the_winning_config():
    # The default config is the empirically-locked winner from the config sweep.
    assert DEFAULT_RELATIONS == frozenset({"is_a"})
    assert DEFAULT_EVIDENCE_EXCLUDE == frozenset()  # IEA kept


@pytest.fixture(scope="module")
def shipped_table(bench_path):
    return pd.read_csv(f"{bench_path}/go_ids_dataframe.csv", index_col=0)


def _digest(pairs_dir) -> dict[str, str]:
    """Map each pair filename to its exact text content."""
    return {p.name: p.read_text() for p in sorted(pairs_dir.glob("*.csv"))}


def test_regeneration_is_byte_identical_across_runs(go_data_path, shipped_table, tmp_path):
    # Build once via the table -> deterministic gene lists, then write twice and diff bytes.
    pairs = build_pairs(shipped_table, data_path=go_data_path)  # locked defaults

    out_a, out_b = tmp_path / "run_a", tmp_path / "run_b"
    written_a = write_pairs(pairs, out_a)
    written_b = write_pairs(pairs, out_b)

    assert written_a == written_b
    assert _digest(out_a / "pairs") == _digest(out_b / "pairs")


def test_independent_builds_agree(go_data_path, shipped_table, tmp_path):
    # Two *independent* build_pairs calls (not a shared object) must also agree byte-for-byte:
    # determinism is in the pipeline, not an artifact of reusing one result.
    a = build_pairs(shipped_table, data_path=go_data_path)
    b = build_pairs(shipped_table, data_path=go_data_path)
    write_pairs(a, tmp_path / "a")
    write_pairs(b, tmp_path / "b")
    assert _digest(tmp_path / "a" / "pairs") == _digest(tmp_path / "b" / "pairs")


def test_regeneration_writes_the_full_133(go_data_path, shipped_table, tmp_path):
    pairs = build_pairs(shipped_table, data_path=go_data_path)
    written = write_pairs(pairs, tmp_path)
    # locked config closes the 4-pair gap: all 133 shipped mediators reproduce complete.
    assert len(written) == 133
