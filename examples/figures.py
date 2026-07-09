"""Publication-quality figures for tessera results.

Renders a small set of Nature-style panels from a scored benchmark frame plus the
CausalInteractionBench gene sets, in the idiom of the SpatialProp paper (UMAP + Leiden
clustering, calibrated score rankings, correlation matrices). Typography follows Nature
conventions: a metric-Arial sans (Liberation Sans / Helvetica), de-spined axes, bold panel
letters, vector-safe PDF text, 300-dpi raster.

Usage:
    TESSERA_DATA=/path/to/CausalInteractionBench \
        uv run python examples/figures.py \
        --results results/route_b.csv --out results/figures

Requires the ``viz`` extra: ``uv pip install -e '.[viz]'`` (matplotlib, seaborn, scanpy,
umap-learn, leidenalg, igraph). Data is never vendored; point ``--data`` / ``$TESSERA_DATA``
at a CausalInteractionBench clone.
"""

from __future__ import annotations

import argparse
import os
import warnings

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# Diverging map used for every CES surface, so colour reads consistently across panels.
CES_CMAP = "RdBu_r"
CES_LIM = 0.45


from _console import make_log, head
_log = make_log("fig")


def set_nature_style() -> str:
    """Register the best available metric-Arial sans and set Nature-style rcParams."""
    preferred = ["Arial", "Helvetica", "Helvetica Neue", "Liberation Sans",
                 "TeX Gyre Heros", "Nimbus Sans", "Arimo", "DejaVu Sans"]
    have = {f.name for f in fm.fontManager.ttflist}
    family = next((p for p in preferred if p in have), "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": family,
        "font.sans-serif": [family] + preferred,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.5, "legend.frameon": False,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    return family


def panel_letter(ax, letter: str, dx: float = -0.12, dy: float = 1.04) -> None:
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=13, fontweight="bold",
            va="top", ha="left")


def _save(fig, out: str, name: str) -> None:
    fig.savefig(os.path.join(out, f"{name}.png"))
    fig.savefig(os.path.join(out, f"{name}.pdf"))
    plt.close(fig)


def load_interactions(bench):
    """133 interactions → binary sender/receiver gene-membership matrix and the gene universe."""
    terms = list(bench.terms)
    sender, receiver = {}, {}
    for t in terms:
        p, r = bench.pairs(t)
        sender[t], receiver[t] = set(p), set(r)
    genes = sorted(set().union(*sender.values(), *receiver.values()))
    gi = {g: i for i, g in enumerate(genes)}
    X = np.zeros((len(terms), 2 * len(genes)))
    for i, t in enumerate(terms):
        for g in sender[t]:
            X[i, gi[g]] = 1.0
        for g in receiver[t]:
            X[i, len(genes) + gi[g]] = 1.0
    return terms, genes, X


def embed(X: np.ndarray):
    """PCA → neighbours → UMAP → Leiden, returning (umap_coords, leiden_labels)."""
    import anndata as ad
    import scanpy as sc

    sc.settings.verbosity = 0
    A = ad.AnnData(X)
    sc.pp.pca(A, n_comps=min(30, X.shape[0] - 1))
    sc.pp.neighbors(A, n_neighbors=15, metric="cosine")
    sc.tl.umap(A, min_dist=0.3, random_state=0)
    sc.tl.leiden(A, resolution=1.0, flavor="igraph", n_iterations=2,
                 directed=False, random_state=0)
    return A.obsm["X_umap"], A.obs["leiden"].astype(int).to_numpy()


def fig_overview(terms, X, um, leiden, res: pd.DataFrame, out: str) -> None:
    """Hero panel: benchmark structure (UMAP+Leiden, CES) over the calibration layer
    (CI-error-barred ranking, significance volcano)."""
    ces = res.set_index("term")["ces"].reindex(terms).to_numpy()
    k = int(leiden.max()) + 1
    fig = plt.figure(figsize=(9.4, 8.6))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.34,
                          height_ratios=[1.0, 1.05], left=0.09, right=0.95, top=0.93, bottom=0.08)

    # (a) UMAP, Leiden clusters
    ax = fig.add_subplot(gs[0, 0])
    pal = sns.color_palette("tab10", k)
    for c in range(k):
        m = leiden == c
        ax.scatter(um[m, 0], um[m, 1], s=24, color=pal[c], lw=0.3, edgecolors="white", label=str(c))
    ax.legend(title="Leiden", ncol=2, loc="center left", bbox_to_anchor=(1.0, 0.5),
              handletextpad=0.2, columnspacing=0.7, title_fontsize=7.5)
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2", xticks=[], yticks=[])
    ax.set_title("Interaction gene-set structure")
    panel_letter(ax, "a")

    # (b) UMAP, CES
    ax = fig.add_subplot(gs[0, 1])
    sc2 = ax.scatter(um[:, 0], um[:, 1], c=ces, cmap=CES_CMAP, vmin=-CES_LIM, vmax=CES_LIM,
                     s=24, lw=0.3, edgecolors="white")
    cb = fig.colorbar(sc2, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("CES", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2", xticks=[], yticks=[])
    ax.set_title("Causality Enrichment Score")
    panel_letter(ax, "b")

    # (c) calibrated ranking: top 12 + bottom 6, 95% CI error bars
    ax = fig.add_subplot(gs[1, 0])
    d = res.dropna(subset=["ces"]).sort_values("ces", ascending=False)
    pick = pd.concat([d.head(12), d.tail(6)])
    y = np.arange(len(pick))[::-1]
    vals = pick["ces"].to_numpy()
    lo = (pick["ces"] - pick["ci_low"]).clip(lower=0).to_numpy()
    hi = (pick["ci_high"] - pick["ces"]).clip(lower=0).to_numpy()
    colors = plt.get_cmap(CES_CMAP)((vals / (2 * CES_LIM)) + 0.5)
    ax.barh(y, vals, color=colors, height=0.72, lw=0.4, edgecolor="0.3", zorder=2)
    ax.errorbar(vals, y, xerr=np.vstack([lo, hi]), fmt="none", ecolor="0.35",
                elinewidth=0.8, capsize=1.6, zorder=3)
    ax.axvline(0, color="0.6", lw=0.8, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([t.replace("_", " ")[:26] for t in pick["term"]], fontsize=6.6)
    ax.set_xlabel("CES (95% CI)")
    ax.set_title("Calibrated interaction ranking")
    panel_letter(ax, "c")

    # (d) significance volcano: CES vs -log10(q)
    ax = fig.add_subplot(gs[1, 1])
    q = res["qvalue"].to_numpy(dtype=float)
    qfloor = np.nanmin(q[q > 0]) if np.any(q > 0) else 1e-3
    nlq = -np.log10(np.clip(np.nan_to_num(q, nan=1.0), qfloor, 1.0))
    passes = res["passes_positive_forward"].astype(bool).to_numpy()
    ax.scatter(res["ces"][~passes], nlq[~passes], s=20, c="0.7", lw=0.3,
               edgecolors="white", label="filtered out")
    ax.scatter(res["ces"][passes], nlq[passes], s=22, c=res["ces"][passes], cmap=CES_CMAP,
               vmin=-CES_LIM, vmax=CES_LIM, lw=0.3, edgecolors="white", label="positive-forward")
    ax.axhline(-np.log10(0.05), color="0.55", ls="--", lw=0.8)
    ax.text(ax.get_xlim()[0], -np.log10(0.05), " q = 0.05", fontsize=6.5, va="bottom", color="0.4")
    ax.axvline(0, color="0.7", lw=0.8)
    ax.set(xlabel="CES", ylabel="−log₁₀ q")
    ax.legend(loc="upper left", fontsize=6.8)
    ax.set_title("Significance")
    panel_letter(ax, "d")

    _save(fig, out, "fig1_overview")


def fig_metrics(res_aug: pd.DataFrame, res_base: pd.DataFrame, out: str) -> None:
    """Scoring-metric correlation structure and base/augmented reproducibility."""
    res_aug = res_aug.copy()
    res_aug["ci_width"] = res_aug["ci_high"] - res_aug["ci_low"]
    cols = ["ces", "rho_forward", "rho_reverse", "corr_fwd_rev", "n_cells", "ci_width"]
    nice = {"ces": "CES", "rho_forward": "Forward\ncorrelation",
            "rho_reverse": "Reverse\ncorrelation", "corr_fwd_rev": "Fwd–rev\ncoupling",
            "n_cells": "Cells\nscored", "ci_width": "CI width"}
    C = res_aug[cols].corr(method="spearman").rename(index=nice, columns=nice)
    mask = np.triu(np.ones_like(C, dtype=bool), k=1)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw={"wspace": 0.32})
    sns.heatmap(C, mask=mask, annot=True, fmt="+.2f", cmap=CES_CMAP, vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.6, linecolor="white", annot_kws={"fontsize": 7.5},
                cbar_kws={"label": "rank correlation", "shrink": 0.8}, ax=axes[0])
    axes[0].set_title("Scoring-metric correlations")
    plt.setp(axes[0].get_xticklabels(), rotation=0, fontsize=7)
    plt.setp(axes[0].get_yticklabels(), rotation=0, fontsize=7)
    panel_letter(axes[0], "a", dx=-0.18)

    m = res_base.merge(res_aug, on="term", suffixes=("_base", "_aug"))
    r = m[["ces_base", "ces_aug"]].corr(method="spearman").iloc[0, 1]
    ax = axes[1]
    ax.scatter(m["ces_base"], m["ces_aug"], s=22, color="#2166ac", alpha=0.75,
               lw=0.3, edgecolors="white")
    lo = float(min(m["ces_base"].min(), m["ces_aug"].min()))
    hi = float(max(m["ces_base"].max(), m["ces_aug"].max()))
    ax.plot([lo, hi], [lo, hi], "--", color="0.6", lw=0.9)
    ax.set(xlabel="CES, base test", ylabel="CES, augmented test")
    ax.set_title(f"Run reproducibility (rank agreement {r:+.2f})")
    panel_letter(ax, "b", dx=-0.16)
    _save(fig, out, "fig2_metrics")


def fig_response_profiles(curves: pd.DataFrame, res: pd.DataFrame, out: str) -> None:
    """Real model behaviour: example response-to-perturbation curves (his Fig-4D idiom) and a
    UMAP of the interactions in response-behaviour space, coloured by CES."""
    import anndata as ad
    import scanpy as sc

    sc.settings.verbosity = 0
    fwd_cols = sorted(c for c in curves.columns if c.startswith("fwd_"))
    rev_cols = sorted(c for c in curves.columns if c.startswith("rev_"))
    levels = np.power(10.0, np.linspace(0, 1, len(fwd_cols)))
    cur = curves.set_index("term")
    terms = list(cur.index)
    feat = cur[fwd_cols + rev_cols].to_numpy(float)
    ces = res.set_index("term")["ces"].reindex(terms).to_numpy()

    Z = (feat - feat.mean(0)) / (feat.std(0) + 1e-9)
    A = ad.AnnData(Z)
    sc.pp.neighbors(A, n_neighbors=15, use_rep="X")
    sc.tl.umap(A, min_dist=0.3, random_state=0)
    um = A.obsm["X_umap"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw={"wspace": 0.3})

    d = res.set_index("term")["ces"].reindex(terms)
    examples = list(d.sort_values(ascending=False).index[:2]) + [d.abs().idxmin(), d.idxmin()]
    pal = sns.color_palette("Dark2", len(examples))
    ax = axes[0]
    for j, t in enumerate(examples):
        ax.plot(levels, cur.loc[t, fwd_cols].to_numpy(float), color=pal[j], lw=1.7,
                label=t.replace("_", " ")[:18])
        ax.plot(levels, cur.loc[t, rev_cols].to_numpy(float), color=pal[j], lw=1.1, ls="--")
    ax.axhline(1.0, color="0.7", lw=0.7, zorder=0)
    ax.set(xlabel="Perturbation level", ylabel="Normalized response")
    ax.set_title("Response curves (solid forward, dashed reverse)")
    ax.legend(fontsize=6.5, loc="best")
    panel_letter(ax, "a", dx=-0.16)

    ax = axes[1]
    sc2 = ax.scatter(um[:, 0], um[:, 1], c=ces, cmap=CES_CMAP, vmin=-CES_LIM, vmax=CES_LIM,
                     s=24, lw=0.3, edgecolors="white")
    cb = fig.colorbar(sc2, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("CES", fontsize=8)
    ax.set(xlabel="Behaviour UMAP 1", ylabel="Behaviour UMAP 2", xticks=[], yticks=[])
    ax.set_title("Interactions in model-behaviour space")
    panel_letter(ax, "b", dx=-0.14)
    _save(fig, out, "fig4_response_profiles")


def fig_response_similarity(curves: pd.DataFrame, out: str) -> None:
    """Biologically meaningful similarity: which interactions RESPOND alike under the model.
    Correlation of per-interaction response-curve vectors (forward+reverse), clustered."""
    fwd_cols = sorted(c for c in curves.columns if c.startswith("fwd_"))
    rev_cols = sorted(c for c in curves.columns if c.startswith("rev_"))
    cur = curves.set_index("term")
    feat = cur[fwd_cols + rev_cols].to_numpy(float)
    corr = np.corrcoef(feat)
    n = len(cur)
    cg = sns.clustermap(pd.DataFrame(corr, index=cur.index, columns=cur.index), cmap="vlag",
                        center=0, vmin=-1, vmax=1, figsize=(8.6, 8.6),
                        xticklabels=False, yticklabels=False, dendrogram_ratio=0.11,
                        cbar_pos=(0.02, 0.83, 0.03, 0.14),
                        cbar_kws={"label": "response-profile corr."})
    cg.ax_heatmap.set_xlabel(f"{n} scorable interactions")
    cg.ax_heatmap.set_ylabel(f"{n} scorable interactions")
    cg.fig.suptitle("Response-profile similarity (model behaviour), clustered", y=1.0,
                    fontsize=10, fontweight="bold")
    cg.savefig(os.path.join(out, "fig5_response_similarity.png"))
    cg.savefig(os.path.join(out, "fig5_response_similarity.pdf"))
    plt.close(cg.fig)


def fig_celltype_localization(ctces: pd.DataFrame, out: str) -> None:
    """Cell-type-specific causal localization: the (interaction x receiver celltype) CES with the
    global celltype gradient and per-interaction means removed, so each cell shows the
    *interaction-specific* enrichment beyond any main effect. Tests the SpatialProp paper's
    "consistent across cell types" claim."""
    d = ctces.dropna(subset=["ces"]).copy()
    M = d.pivot_table(index="term", columns="celltype", values="ces", aggfunc="mean")
    M = M[M.notna().sum(1) >= 3]
    grand = float(np.nanmean(M.values))
    resid = M.sub(M.mean(axis=1), axis=0).sub(M.mean(axis=0), axis=1) + grand
    var_main = 1 - np.nanvar(resid.values) / np.nanvar(M.values - grand)
    cg = sns.clustermap(
        resid.fillna(0.0), cmap=CES_CMAP, center=0, vmin=-0.5, vmax=0.5,
        figsize=(7.8, 9.2), linewidths=0.15, linecolor="white",
        dendrogram_ratio=(0.10, 0.05), cbar_pos=(0.02, 0.86, 0.03, 0.10),
        cbar_kws={"label": "deconfounded CES"},
        yticklabels=[t.replace("_", " ")[:24] for t in resid.index], xticklabels=True,
    )
    cg.ax_heatmap.set_xlabel("receiver cell type")
    cg.ax_heatmap.set_ylabel("")
    cg.ax_heatmap.tick_params(axis="y", labelsize=5.5)
    cg.ax_heatmap.tick_params(axis="x", labelsize=6.5)
    cg.fig.suptitle(f"Cell-type-specific causal localization (deconfounded; "
                    f"{1 - var_main:.0%} interaction-specific)", y=1.0, fontsize=10,
                    fontweight="bold")
    cg.savefig(os.path.join(out, "fig6_celltype_localization.png"))
    cg.savefig(os.path.join(out, "fig6_celltype_localization.pdf"))
    plt.close(cg.fig)


def fig_clustered(clustered: pd.DataFrame, out: str, top: int = 20) -> None:
    """Spatially-valid inference: naive (cell-as-unit) CES interval vs the cluster-robust interval
    that treats the tissue region as the independent unit. A forest plot of the top interactions,
    showing how the honest interval widens and which 'significant' calls do not survive."""
    d = clustered.copy()
    if "n_cells" in d:
        d = d[d["n_cells"] > 0]
    d = d[d["cluster_ces"].notna()].sort_values("ces", ascending=False).head(top)
    if d.empty:
        return
    y = np.arange(len(d))[::-1]
    nai = d["ces"].to_numpy()
    nlo = (d["ces"] - d["ci_low"]).clip(lower=0).to_numpy()
    nhi = (d["ci_high"] - d["ces"]).clip(lower=0).to_numpy()
    clu = d["cluster_ces"].to_numpy()
    clo = (d["cluster_ces"] - d["cluster_ci_low"]).clip(lower=0).to_numpy()
    chi = (d["cluster_ci_high"] - d["cluster_ces"]).clip(lower=0).to_numpy()
    clu_sig = (d["cluster_ci_low"] > 0).to_numpy()

    n_clusters = int(d["n_clusters"].dropna().median()) if d["n_clusters"].notna().any() else 0
    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(d) + 1.6))
    ax.errorbar(nai, y + 0.16, xerr=np.vstack([nlo, nhi]), fmt="o", ms=4, color="#b2182b",
                elinewidth=1.0, capsize=2, label="naive (per cell)")
    ax.errorbar(clu, y - 0.16, xerr=np.vstack([clo, chi]), fmt="s", ms=4, color="#2166ac",
                elinewidth=1.0, capsize=2, label=f"region-clustered (n={n_clusters})")
    for yi, sig in zip(y, clu_sig, strict=True):
        if not sig:
            ax.axhspan(yi - 0.45, yi + 0.45, color="0.93", zorder=0)
    ax.axvline(0, color="0.5", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([t.replace("_", " ")[:26] for t in d["term"]], fontsize=6.8)
    ax.set_xlabel("CES (95% CI)")
    ax.set_title("Spatially-valid inference: naive vs region-clustered CES\n"
                 "(shaded = cluster interval includes 0, i.e. naive significance not supported)",
                 fontsize=9.5)
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    _save(fig, out, "fig7_clustered_inference")


def fig_experimental_validation(
    clustered: pd.DataFrame, validation: pd.DataFrame, out: str
) -> None:
    """Two independent views per interaction: the model's spatially-valid CES (x) and how well the
    GO receiver SET overlaps an experimental cytokine signature (y, Immune Dictionary). NOTE: the
    y-axis is a property of the benchmark's gene-set definition, NOT of the model's prediction;
    GO and the experimental signature both encode 'response to X', so the overlap is partly
    expected by construction (see FINDING-experimental-validation.md, failed-review caveats).
    Descriptive map only; do not read the high-y / low-x corner as 'the model misses biology'."""
    m = clustered.merge(validation, on="term", how="left")
    if "cluster_ces" not in m or "fold_enrichment" not in m:
        return
    m = m[m["n_cells"] > 0] if "n_cells" in m else m
    x = m["cluster_ces"].to_numpy(dtype=float)
    fold = m["fold_enrichment"].to_numpy(dtype=float)
    model_sig = ((m.get("cluster_qvalue", 1.0) < 0.05)
                 & (m.get("cluster_ci_low", -1.0) > 0)).to_numpy()
    exp_val = m.get("validated", False).fillna(False).to_numpy().astype(bool)
    testable = np.isfinite(fold)
    y = np.where(testable & (fold > 0), np.log2(np.clip(fold, 1e-3, None)), np.nan)

    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    tiers = [
        ("CES-significant & GO-set exp.-supported", model_sig & exp_val, "#b2182b", "o", 60),
        ("GO-set exp.-supported, low CES", ~model_sig & exp_val, "#2166ac", "s", 46),
        ("CES-significant, GO-set unsupported", model_sig & ~exp_val & testable,
         "#f4a582", "o", 40),
        ("neither", ~model_sig & ~exp_val & testable, "0.7", "o", 26),
    ]
    for label, mask, color, marker, size in tiers:
        if mask.any():
            ax.scatter(x[mask], y[mask], s=size, c=color, marker=marker, lw=0.4,
                       edgecolors="white", label=label, zorder=3)
    # untestable interactions: a rug along the bottom so they are visible but not over-claimed
    unt = ~testable
    if unt.any():
        ax.scatter(x[unt], np.full(unt.sum(), ax.get_ylim()[0] if False else np.nan), s=0)
        ymin = np.nanmin(y) - 0.6 if np.isfinite(y).any() else -1.0
        ax.scatter(x[unt], np.full(unt.sum(), ymin), s=18, c="0.85", marker="|",
                   label="untestable (no signature)", zorder=2)
    ax.axhline(np.log2(1.0), color="0.6", lw=0.8, ls="--")
    ax.axvline(0, color="0.6", lw=0.8)
    ax.text(ax.get_xlim()[1], 0.02, " no enrichment", fontsize=6.5, va="bottom", color="0.4")
    # label the load-bearing interactions
    labels = {"interleukin_1": "IL-1", "interferon_alpha": "IFN-α", "interferon_beta": "IFN-β",
              "type_ii_interferon": "IFN-γ", "tumor_necrosis_factor": "TNF",
              "interleukin_4": "IL-4", "granulocyte_macrophage_colony_stimulating_factor": "GM-CSF",
              "transforming_growth_factor_beta": "TGF-β"}
    for i, t in enumerate(m["term"].to_numpy()):
        if t in labels and np.isfinite(y[i]):
            ax.annotate(labels[t], (x[i], y[i]), fontsize=7, ha="left", va="bottom",
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("model: spatially-valid CES (region-clustered)")
    ax.set_ylabel("benchmark GO set: log₂ experimental overlap (Immune Dictionary)")
    ax.set_title("Two views per interaction: model causal score × GO-set experimental overlap\n"
                 "(y is a benchmark gene-set property, partly tautological; not model accuracy)",
                 fontsize=9)
    ax.legend(loc="upper left", fontsize=6.2, framealpha=0.9)
    fig.tight_layout()
    _save(fig, out, "fig8_experimental_validation")


def fig_similarity(terms, X, out: str) -> None:
    """Hierarchically clustered interaction-vs-interaction gene-membership correlation."""
    corr = np.corrcoef(X)
    cg = sns.clustermap(pd.DataFrame(corr, index=terms, columns=terms), cmap="mako",
                        figsize=(8.4, 8.4), xticklabels=False, yticklabels=False,
                        dendrogram_ratio=0.11, cbar_pos=(0.02, 0.83, 0.03, 0.14),
                        cbar_kws={"label": "gene-membership corr."})
    cg.ax_heatmap.set_xlabel("133 interactions")
    cg.ax_heatmap.set_ylabel("133 interactions")
    cg.fig.suptitle("Interaction similarity, hierarchically clustered", y=1.0, fontsize=10,
                    fontweight="bold")
    cg.savefig(os.path.join(out, "fig3_similarity.png"))
    cg.savefig(os.path.join(out, "fig3_similarity.pdf"))
    plt.close(cg.fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render tessera publication figures.")
    ap.add_argument("--results", required=True, help="scored benchmark CSV (primary run)")
    ap.add_argument("--results-base", default=None, help="optional 2nd run for reproducibility")
    ap.add_argument("--curves", default=None,
                    help="optional response_curves.csv → behaviour-space figures (fig4, fig5)")
    ap.add_argument("--celltype-ces", default=None,
                    help="optional celltype_ces.csv → deconfounded localization figure (fig6)")
    ap.add_argument("--clustered-ces", default=None,
                    help="optional clustered_ces.csv → naive-vs-cluster-robust forest plot (fig7)")
    ap.add_argument("--validation", default=None,
                    help="optional immune_dictionary_validation.csv → model×experiment map (fig8); "
                         "needs --clustered-ces for the model axis")
    ap.add_argument("--data", default=os.environ.get("TESSERA_DATA"),
                    help="CausalInteractionBench dir (else $TESSERA_DATA)")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()

    if args.data:
        os.environ["TESSERA_DATA"] = args.data
    os.makedirs(args.out, exist_ok=True)
    fam = set_nature_style()
    _log(f"font: {fam}")

    from tessera import Benchmark

    bench = Benchmark()
    res = pd.read_csv(args.results)
    res_base = pd.read_csv(args.results_base) if args.results_base else res

    terms, _genes, X = load_interactions(bench)
    um, leiden = embed(X)
    _log(f"{len(terms)} interactions, {int(leiden.max()) + 1} Leiden clusters")

    fig_overview(terms, X, um, leiden, res, args.out)
    fig_metrics(res, res_base, args.out)
    fig_similarity(terms, X, args.out)
    wrote = "fig1_overview, fig2_metrics, fig3_similarity"

    if args.curves and os.path.exists(args.curves):
        curves = pd.read_csv(args.curves)
        fig_response_profiles(curves, res, args.out)
        fig_response_similarity(curves, args.out)
        wrote += ", fig4_response_profiles, fig5_response_similarity"

    if args.celltype_ces and os.path.exists(args.celltype_ces):
        fig_celltype_localization(pd.read_csv(args.celltype_ces), args.out)
        wrote += ", fig6_celltype_localization"

    if args.clustered_ces and os.path.exists(args.clustered_ces):
        fig_clustered(pd.read_csv(args.clustered_ces), args.out)
        wrote += ", fig7_clustered_inference"

    if (args.validation and os.path.exists(args.validation)
            and args.clustered_ces and os.path.exists(args.clustered_ces)):
        fig_experimental_validation(
            pd.read_csv(args.clustered_ces), pd.read_csv(args.validation), args.out)
        wrote += ", fig8_experimental_validation"

    head(f"wrote {wrote} (.png + .pdf) to {args.out}")


if __name__ == "__main__":
    main()
