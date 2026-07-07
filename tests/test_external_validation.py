"""Tests for experimental validation of interactions against cytokine signatures (torch-free)."""

from __future__ import annotations

import numpy as np

from tessera.external import validate_interactions


class _FakeBench:
    """Minimal Benchmark stand-in: term -> (production, response) gene-set tuple."""

    def __init__(self, pairs):
        self._pairs = pairs
        self.terms = list(pairs)

    def pairs(self, t):
        return self._pairs[t]


def test_validation_recovers_overlap_signal():
    # 'good' interaction: its GO receiver set is mostly inside the experimental signature.
    sig_genes = {f"G{i}" for i in range(200)}
    pairs = {
        "good": (["S1"], [f"G{i}" for i in range(40)]),          # 40 genes, all in signature
        "bad": (["S2"], [f"X{i}" for i in range(40)]),           # 40 genes, none in signature
        "unmapped": (["S3"], [f"G{i}" for i in range(40)]),      # no cytokine mapping
    }
    bench = _FakeBench(pairs)
    mapping = {"good": ["CK"], "bad": ["CK"]}  # 'unmapped' deliberately absent
    df = validate_interactions(bench, {"CK": sig_genes}, mapping=mapping, universe=20000)
    row = df.set_index("term")

    assert bool(row.loc["good", "validated"]) is True
    assert row.loc["good", "overlap"] == 40
    assert row.loc["good", "fold_enrichment"] > 5
    assert row.loc["good", "qvalue"] < 0.05

    assert bool(row.loc["bad", "validated"]) is False
    assert row.loc["bad", "overlap"] == 0

    # unmapped -> untestable, NOT refuted (NaN p/q, validated False, signature size 0)
    assert np.isnan(row.loc["unmapped", "pvalue"])
    assert row.loc["unmapped", "n_signature"] == 0
    assert bool(row.loc["unmapped", "validated"]) is False


def test_empty_signature_is_untestable_not_refuted():
    bench = _FakeBench({"t": (["S"], ["A", "B", "C"])})
    df = validate_interactions(bench, {"CK": set()}, mapping={"t": ["CK"]})
    r = df.iloc[0]
    assert r["n_signature"] == 0
    assert np.isnan(r["pvalue"]) and np.isnan(r["qvalue"])
    assert bool(r["validated"]) is False
