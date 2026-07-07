"""Cytokine-specificity decoder — the model-level validation (designed to beat the GO-set failure).

Given the model's predicted response programs (one per cytokine interaction: a per-gene predicted
change over the panel) and the independent experimental signatures (Immune Dictionary, conserved
core), score each program against EVERY cytokine's signature and ask whether it best-matches the
CORRECT cytokine. Diagonal dominance of the resulting confusion matrix = the model encodes
cytokine-*specific* causal biology, not a generic response — the property the raw-overlap version
could not show.

Scoring is rank-based (AUROC of signature membership within the program's ranked predicted change),
so it is not the anticonservative hypergeometric, and specificity (own vs other) controls the
signature-size confound. Significance of the headline decoding accuracy uses a binomial null
(under no specificity each program decodes to a uniformly random cytokine).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binom, rankdata

from tessera.external.immune_dictionary import INTERACTION_TO_CYTOKINE


def _auroc(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    """AUROC of ``pos_mask`` membership ranked by ``scores`` (higher score = predicted up)."""
    pos = int(pos_mask.sum())
    neg = int((~pos_mask).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(scores)  # ties → average rank, the standard AUROC tie handling
    return float((r[pos_mask].sum() - pos * (pos + 1) / 2) / (pos * neg))


@dataclass
class SpecificityResult:
    matrix: pd.DataFrame      # rows = interaction term, cols = cytokine signature, values = AUROC
    decoding_accuracy: float  # fraction of own-cytokine terms whose argmax is their own cytokine
    n_decoded: int
    n_terms: int
    n_cytokines: int
    pvalue: float             # binomial: P(>= n_decoded correct | uniform 1/n_cytokines)
    per_term: pd.DataFrame    # per-term: own/best AUROC, best match, correct


def decode_specificity(
    programs: pd.DataFrame,
    signatures: dict[str, set[str]],
    mapping: dict[str, list[str]] | None = None,
    min_panel_genes: int = 3,
) -> SpecificityResult:
    """Build the cytokine-specificity confusion matrix from model-predicted programs.

    ``programs``: index = interaction term, columns = panel gene names, values = predicted per-gene
    change. ``signatures``: ``{cytokine: experimental gene set}``. A cytokine is a column only if
    its signature has at least ``min_panel_genes`` genes in the panel. Decoding accuracy is computed
    over terms whose mapped cytokine appears as a column.
    """
    mapping = mapping if mapping is not None else INTERACTION_TO_CYTOKINE
    panel = [str(g).upper() for g in programs.columns]
    panel_arr = np.array(panel)

    # cytokine -> boolean panel mask of its experimental signature (>= min_panel_genes in panel)
    cyto_mask: dict[str, np.ndarray] = {}
    for cyto, genes in signatures.items():
        gset = {str(g).upper() for g in genes}
        m = np.isin(panel_arr, list(gset))
        if int(m.sum()) >= min_panel_genes:
            cyto_mask[cyto] = m
    cols = list(cyto_mask)

    terms = list(programs.index)
    mat = np.full((len(terms), len(cols)), np.nan)
    for i, t in enumerate(terms):
        prog = programs.loc[t].to_numpy(dtype=float)
        for j, c in enumerate(cols):
            mat[i, j] = _auroc(prog, cyto_mask[c])
    matrix = pd.DataFrame(mat, index=terms, columns=cols)

    rows = []
    n_decoded = 0
    n_own = 0
    for t in terms:
        own = next((k for k in mapping.get(t, []) if k in cols), None)
        row = matrix.loc[t]
        best_c = row.idxmax() if row.notna().any() else None
        own_auroc = float(row[own]) if own is not None else float("nan")
        others = row.drop(labels=[own]) if own is not None else row
        best_other = others.idxmax() if others.notna().any() else None
        best_other_v = float(others.max()) if others.notna().any() else float("nan")
        correct = own is not None and best_c == own
        if own is not None:
            n_own += 1
            n_decoded += int(correct)
        rows.append({"term": t, "own_cytokine": own, "own_auroc": own_auroc,
                     "best_other": best_other, "best_other_auroc": best_other_v,
                     "best_match": best_c, "correct": bool(correct)})

    acc = n_decoded / n_own if n_own else float("nan")
    pvalue = (float(binom.sf(n_decoded - 1, n_own, 1.0 / len(cols)))
              if n_own and cols else float("nan"))
    return SpecificityResult(
        matrix=matrix, decoding_accuracy=acc, n_decoded=n_decoded, n_terms=n_own,
        n_cytokines=len(cols), pvalue=pvalue, per_term=pd.DataFrame(rows),
    )
