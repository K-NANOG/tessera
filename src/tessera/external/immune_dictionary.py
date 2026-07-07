"""Validate CausalInteractionBench interactions against experimental cytokine signatures.

The data (the Immune Dictionary, Cui et al. Nature 2024, GSE202186 / Supplementary Table 3) is
NOT vendored. Parse it with :func:`signatures_from_immune_dictionary` (needs ``openpyxl``; the
``[external]`` extra) from the downloaded supplement, then pass the resulting
``{cytokine: response_gene_set}`` mapping to :func:`validate_interactions`. The validation itself
is data-agnostic: any ``{label: gene_set}`` of experimental signatures works.

Method: for each interaction, test whether its GO-curated receiver gene set overlaps the
experimental response signature for the matched cytokine more than chance (one-sided hypergeometric
test over a gene-universe background), BH-FDR across the testable interactions. A strong, FDR-
significant overlap means the benchmark's response *definition* is experimentally grounded, not
merely GO-co-annotated. Because experimental signatures are cell-type-specific, restrict to a
*conserved* signature (genes induced across several cell types) so the comparison holds at the
conserved-program level rather than relying on cell-type identity.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from tessera.calibration import bh_fdr

#: Benchmark interaction term -> Immune Dictionary cytokine label(s). Extend as needed; an
#: interaction with no entry (or no signature) is reported as untestable, never as refuted.
INTERACTION_TO_CYTOKINE: dict[str, list[str]] = {
    "interleukin_1": ["IL1a", "IL1b"],
    "interleukin_2": ["IL2"],
    "interleukin_3": ["IL3"],
    "interleukin_4": ["IL4"],
    "interleukin_6": ["IL6"],
    "interleukin_9": ["IL9"],
    "interleukin_10": ["IL10"],
    "interleukin_12": ["IL12"],
    "interleukin_13": ["IL13"],
    "interleukin_15": ["IL15"],
    "interleukin_17": ["IL17A", "IL17F"],
    "interleukin_18": ["IL18"],
    "interleukin_33": ["IL33"],
    "tumor_necrosis_factor": ["TNFa"],
    "transforming_growth_factor_beta": ["TGF-beta-1"],
    "granulocyte_macrophage_colony_stimulating_factor": ["GM-CSF"],
    "granulocyte_colony_stimulating_factor": ["G-CSF"],
    "macrophage_colony_stimulating_factor": ["M-CSF"],
    "type_i_interferon": ["IFNa1", "IFNb"],
    "interferon_alpha": ["IFNa1"],
    "interferon_beta": ["IFNb"],
    "interferon_gamma": ["IFNg"],
    "type_ii_interferon": ["IFNg"],
    "type_iii_interferon": ["IFNl2"],
    "vascular_endothelial_growth_factor": ["VEGF"],
    "epidermal_growth_factor": ["EGF"],
    "fibroblast_growth_factor": ["FGF-basic"],
    "hepatocyte_growth_factor": ["HGF"],
    "insulin_like_growth_factor": ["IGF-I"],
    "prolactin": ["Prolactin"],
    "leptin": ["Leptin"],
    "stem_cell_factor": ["SCF"],
    "thrombopoietin": ["TPO"],
}


def signatures_from_immune_dictionary(
    xlsx_path: str | os.PathLike,
    min_celltypes: int = 3,
    fdr: float = 0.05,
) -> dict[str, set[str]]:
    """Parse Immune Dictionary Supplementary Table 3 → ``{cytokine: conserved response gene set}``.

    One sheet per cell type, columns ``Cytokine_Str / Gene / FDR``. A gene enters a cytokine's
    *conserved* signature if it is an FDR-significant DEG in at least ``min_celltypes`` cell types
    (uppercased). Requires ``openpyxl``.
    """
    import collections

    import openpyxl

    wb = openpyxl.load_workbook(os.fspath(xlsx_path), read_only=True)
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for sheet in wb.sheetnames:
        for row in wb[sheet].iter_rows(min_row=2, values_only=True):
            if not row or row[3] is None or row[4] is None:
                continue
            try:
                row_fdr = float(row[6])
            except (TypeError, ValueError):
                row_fdr = 1.0
            if row_fdr < fdr:
                counts[str(row[3])][str(row[4]).upper()] += 1
    return {c: {g for g, n in gc.items() if n >= min_celltypes} for c, gc in counts.items()}


def validate_interactions(
    bench,
    signatures: dict[str, set[str]],
    mapping: dict[str, list[str]] | None = None,
    universe: int = 20000,
    terms: list[str] | None = None,
) -> pd.DataFrame:
    """Hypergeometric overlap of each interaction's GO receiver set vs its experimental signature.

    Returns one row per interaction: ``n_go`` (receiver-set size), ``n_signature`` (experimental
    conserved-signature size), ``overlap``, ``fold_enrichment``, ``pvalue`` (one-sided
    hypergeometric), ``qvalue`` (BH across testable interactions), and ``validated`` (q < 0.05).
    Untestable interactions (no cytokine mapping, or an empty signature) get NaN p/q and
    ``validated = False`` — *untestable, not refuted*.
    """
    mapping = mapping if mapping is not None else INTERACTION_TO_CYTOKINE
    term_list = terms if terms is not None else list(bench.terms)
    rows = []
    for t in term_list:
        keys = mapping.get(t)
        go = {g.upper() for g in bench.pairs(t)[1]}
        sig: set[str] = set()
        if keys:
            for k in keys:
                sig |= signatures.get(k, set())
        n_go, n_sig = len(go), len(sig)
        if not keys or n_sig == 0 or n_go == 0:
            rows.append({"term": t, "cytokine": ",".join(keys) if keys else None,
                         "n_go": n_go, "n_signature": n_sig, "overlap": 0,
                         "fold_enrichment": np.nan, "pvalue": np.nan})
            continue
        overlap = len(go & sig)
        pvalue = float(hypergeom.sf(overlap - 1, universe, n_sig, n_go)) if overlap > 0 else 1.0
        expected = n_sig * n_go / universe
        fold = (overlap / expected) if expected > 0 else np.nan
        rows.append({"term": t, "cytokine": ",".join(keys), "n_go": n_go, "n_signature": n_sig,
                     "overlap": overlap, "fold_enrichment": fold, "pvalue": pvalue})

    df = pd.DataFrame(rows)
    p = df["pvalue"].to_numpy(dtype=float)
    q = np.full(len(df), np.nan)
    testable = np.isfinite(p)
    if testable.any():
        q[testable] = bh_fdr(p[testable])
    df["qvalue"] = q
    df["validated"] = (df["qvalue"] < 0.05).fillna(False)
    return df.sort_values(["validated", "fold_enrichment"], ascending=[False, False],
                          na_position="last").reset_index(drop=True)
