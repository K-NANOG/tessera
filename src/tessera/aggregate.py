"""Cross-interaction aggregation and reporting.

The benchmark's headline number (mean CES ~ 0.094) is the *unfiltered* mean difference-of-
Spearman over the adequately-captured interactions (>=1 sender and >=1 receiver gene). The
preprint applies a positive-forward filter only as a SEPARATE downstream step, reported
qualitatively ("generally positive CES") with no published number, so it does NOT condition
the 0.094. The positive-forward filter can still inflate a mean, so we expose CES both with and
without it (and never compare a positive-forward mean against 0.094 as if like-for-like), plus a
one-row-per-interaction table in the benchmark's output style.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from tessera.ces import CESResult


def positive_forward_filter(results: list[CESResult]) -> list[CESResult]:
    """Keep only interactions with a positive forward correlation (the benchmark's filter)."""
    return [r for r in results if r.rho_forward > 0]


def aggregate_ces(results: list[CESResult]) -> dict:
    """Summary CES, reported both before and after the positive-forward filter.

    Reporting both is the selection-aware move: the post-filter mean is the benchmark's headline,
    but it conditions on a positive forward correlation; the pre-filter mean shows the
    unconditional picture.
    """
    all_ces = np.array([r.ces for r in results], dtype=float)
    kept = positive_forward_filter(results)
    kept_ces = np.array([r.ces for r in kept], dtype=float)
    return {
        "n_interactions": len(results),
        "mean_ces_all": float(np.nanmean(all_ces)) if all_ces.size else float("nan"),
        "median_ces_all": float(np.nanmedian(all_ces)) if all_ces.size else float("nan"),
        "n_positive_forward": len(kept),
        "mean_ces_positive_forward": float(np.nanmean(kept_ces)) if kept_ces.size else float("nan"),
        "median_ces_positive_forward": (
            float(np.nanmedian(kept_ces)) if kept_ces.size else float("nan")
        ),
    }


@dataclass
class CelltypeLeaderboard:
    """Decision-grade views of the per-(term, receiver-celltype) CES matrix.

    - ``by_interaction[term]``, receiver cell types ranked by CES for one interaction
      ("which cell types are causally enriched for interaction X?").
    - ``by_celltype[celltype]``, interactions ranked by CES for one receiver cell type
      ("what does cell type Y respond to?").
    - ``celltype_summary``, one row per receiver cell type with the selection-aware
      (pre/post positive-forward) CES summary, ranked by post-filter mean CES.

    Under-powered cells (NaN CES, below the ``celltype_ces`` ``min_cells`` floor) are **kept**
    in the ranked frames (flagged ``underpowered=True``, sorted last) but **excluded** from the
    summary means, so they are visible yet never inflate or deflate the headline numbers.
    """

    by_interaction: dict[str, pd.DataFrame]
    by_celltype: dict[str, pd.DataFrame]
    celltype_summary: pd.DataFrame


def celltype_leaderboard(df: pd.DataFrame, top: int | None = None) -> CelltypeLeaderboard:
    """Build leaderboards + per-celltype selection-aware summaries from the long per-celltype frame.

    Pure pandas over the (term × celltype) table, no CES is recomputed. ``top`` truncates each
    ranked frame to its best ``top`` rows.
    """
    if df.empty or "celltype" not in df.columns:
        return CelltypeLeaderboard({}, {}, pd.DataFrame())

    work = df.copy()
    work["underpowered"] = work["ces"].isna()

    def _rank(sub: pd.DataFrame) -> pd.DataFrame:
        s = sub.sort_values("ces", ascending=False, na_position="last").reset_index(drop=True)
        return s.head(top) if top is not None else s

    by_interaction = {t: _rank(g) for t, g in work.groupby("term", sort=False)}
    by_celltype = {c: _rank(g) for c, g in work.groupby("celltype", sort=False)}

    rows = []
    for celltype, g in work.groupby("celltype", sort=False):
        powered = g[~g["underpowered"]]
        ces_all = powered["ces"].to_numpy(dtype=float)
        kept = powered[powered["passes_positive_forward"]]
        ces_pf = kept["ces"].to_numpy(dtype=float)
        rows.append(
            {
                "celltype": celltype,
                "n_interactions": int(len(g)),
                "n_underpowered": int(g["underpowered"].sum()),
                "n_positive_forward": int(len(kept)),
                "mean_ces_all": float(np.nanmean(ces_all)) if ces_all.size else float("nan"),
                "median_ces_all": float(np.nanmedian(ces_all)) if ces_all.size else float("nan"),
                "mean_ces_positive_forward": (
                    float(np.nanmean(ces_pf)) if ces_pf.size else float("nan")
                ),
                "median_ces_positive_forward": (
                    float(np.nanmedian(ces_pf)) if ces_pf.size else float("nan")
                ),
            }
        )
    celltype_summary = pd.DataFrame(rows)
    if not celltype_summary.empty:
        celltype_summary = celltype_summary.sort_values(
            "mean_ces_positive_forward", ascending=False, na_position="last"
        ).reset_index(drop=True)
    return CelltypeLeaderboard(by_interaction, by_celltype, celltype_summary)


def benchmark_dataframe(results: list[CESResult]) -> pd.DataFrame:
    """One row per interaction: CES, component rhos, calibration, and filter membership."""
    rows = []
    for r in results:
        rows.append(
            {
                "term": r.term,
                "celltype": r.celltype,
                "ces": r.ces,
                "rho_forward": r.rho_forward,
                "rho_reverse": r.rho_reverse,
                "corr_fwd_rev": r.corr_fwd_rev,
                "ci_low": r.ci.low if r.ci is not None else np.nan,
                "ci_high": r.ci.high if r.ci is not None else np.nan,
                "pvalue": r.pvalue if r.pvalue is not None else np.nan,
                "qvalue": r.qvalue if r.qvalue is not None else np.nan,
                "n_points": r.n_points,
                "n_cells": r.n_cells,
                "passes_positive_forward": r.passes_positive_forward,
            }
        )
        if r.cluster_ci is not None:
            cc = r.cluster_ci
            rows[-1].update(
                {
                    "cluster_ces": cc.ces,
                    "cluster_ci_low": cc.low,
                    "cluster_ci_high": cc.high,
                    "cluster_pvalue": cc.pvalue,
                    "cluster_qvalue": r.cluster_qvalue if r.cluster_qvalue is not None else np.nan,
                    "n_clusters": cc.n_clusters,
                    "naive_cells": cc.naive_cells,
                }
            )
        if r.mixed_ci is not None:
            mc = r.mixed_ci
            rows[-1].update(
                {
                    "mixed_ces": mc.ces,
                    "mixed_ci_low": mc.low,
                    "mixed_ci_high": mc.high,
                    "mixed_pvalue": mc.pvalue,
                    "mixed_qvalue": r.mixed_qvalue if r.mixed_qvalue is not None else np.nan,
                    "mixed_re_var": mc.re_var,
                    "mixed_converged": mc.converged,
                }
            )
        if r.crossed_ci is not None:
            xc = r.crossed_ci
            rows[-1].update(
                {
                    "crossed_ces": xc.ces,
                    "crossed_ci_low": xc.low,
                    "crossed_ci_high": xc.high,
                    "crossed_pvalue": xc.pvalue,
                    "crossed_qvalue": r.crossed_qvalue if r.crossed_qvalue is not None else np.nan,
                    "crossed_n_a": xc.n_a,
                    "crossed_n_b": xc.n_b,
                    "crossed_var_a": xc.var_a,
                    "crossed_var_b": xc.var_b,
                    # False also marks the conservative fallback, where the variance components are
                    # NaN and the interval is the wider of the two one-way analyses.
                    "crossed_converged": xc.converged,
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("ces", ascending=False).reset_index(drop=True)
    return df
