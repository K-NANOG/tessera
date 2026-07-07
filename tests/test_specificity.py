"""Tests for the cytokine-specificity decoder (torch-free)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tessera.external import decode_specificity


def _panel(n=120):
    return [f"G{i}" for i in range(n)]


def _signatures(panel, per=15):
    """3 cytokines, each owning a disjoint block of `per` panel genes as its signature."""
    return {
        "CKA": set(panel[0:per]),
        "CKB": set(panel[per:2 * per]),
        "CKC": set(panel[2 * per:3 * per]),
    }


def _program(panel, hot_genes, hot=2.0, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(0, 0.1, len(panel))
    idx = [panel.index(g) for g in hot_genes]
    v[idx] += hot
    return v


def test_specific_model_decodes_correctly():
    panel = _panel()
    sigs = _signatures(panel)
    mapping = {"a": ["CKA"], "b": ["CKB"], "c": ["CKC"]}
    # each term's predicted program is high on ITS OWN cytokine's signature genes
    progs = pd.DataFrame(
        {g: 0.0 for g in panel}, index=["a", "b", "c"]
    )
    for t, ck in [("a", "CKA"), ("b", "CKB"), ("c", "CKC")]:
        progs.loc[t] = _program(panel, list(sigs[ck]), seed=hash(t) % 100)
    res = decode_specificity(progs, sigs, mapping=mapping)
    assert res.n_cytokines == 3 and res.n_terms == 3
    assert res.decoding_accuracy == 1.0      # all decode to their own cytokine
    assert res.n_decoded == 3
    assert res.pvalue < 0.05                 # 3/3 at chance 1/3 is significant
    # diagonal AUROC should beat off-diagonal for each term
    for t, ck in [("a", "CKA"), ("b", "CKB"), ("c", "CKC")]:
        assert res.matrix.loc[t, ck] == res.matrix.loc[t].max()
        assert res.matrix.loc[t, ck] > 0.8


def test_generic_model_does_not_decode():
    # a model whose program is identical (generic) for every cytokine -> no specificity.
    panel = _panel()
    sigs = _signatures(panel)
    mapping = {"a": ["CKA"], "b": ["CKB"], "c": ["CKC"]}
    generic = _program(panel, list(sigs["CKA"]), seed=1)  # always looks like CKA
    progs = pd.DataFrame([generic, generic, generic], index=["a", "b", "c"], columns=panel)
    res = decode_specificity(progs, sigs, mapping=mapping)
    # every term decodes to CKA -> only 'a' is correct -> accuracy 1/3, not significant
    assert res.decoding_accuracy < 0.5
    assert res.pvalue > 0.05


def test_signature_below_panel_floor_dropped():
    panel = _panel(n=20)
    sigs = {"CKA": set(panel[:15]), "CKtiny": {panel[0], panel[1]}}  # CKtiny has only 2 in panel
    progs = pd.DataFrame([_program(panel, panel[:15])], index=["a"], columns=panel)
    res = decode_specificity(progs, sigs, mapping={"a": ["CKA"]}, min_panel_genes=3)
    assert "CKtiny" not in res.matrix.columns and "CKA" in res.matrix.columns
