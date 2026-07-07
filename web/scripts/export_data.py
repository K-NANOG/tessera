#!/usr/bin/env python
"""Export Sun's real MERFISH dataset + every tessera result CSV to compact JSON for the web demo.

All numbers here are real artifacts:
  - data/aging_coronal.h5ad           Sun's aging-brain coronal MERFISH (1.45M cells)
  - results/tessera/route_b_adapter.csv   the 133-interaction CES leaderboard (canonical run)
  - results/canonical/clustered_ces.csv   naive vs spatially-valid (cluster-robust) inference
  - results/canonical/celltype_ces.csv    receiver-cell-type-resolved CES
  - results/canonical/response_curves.csv  forward/reverse dose-response across the 10 levels
  - CausalInteractionBench/pairs/*.csv     the GO production/response gene sets

Run from anywhere; paths resolve relative to the repository root. The source data and
result CSVs are not distributed with the repo; the exported JSON under web/public/data is.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # repository root
WEB = Path(__file__).resolve().parents[1]  # web/
OUT = WEB / "public" / "data"
OUT.mkdir(parents=True, exist_ok=True)

# representative sections: youngest + oldest, ~22k cells each
SECTIONS = [("B3", 22000), ("B17", 22000)]
RNG = np.random.default_rng(444)  # Sun's seed


def write(name: str, obj) -> None:
    p = OUT / name
    p.write_text(json.dumps(obj, separators=(",", ":")))
    print(f"  wrote {name}  ({p.stat().st_size/1024:.0f} KB)")


def export_spatial() -> None:
    h5 = ROOT / "tessera" / "data" / "aging_coronal.h5ad"
    a = ad.read_h5ad(h5, backed="r")
    obs = a.obs
    sp = a.obsm["spatial"]
    celltypes = sorted(obs["celltype"].astype(str).unique())
    regions = sorted(obs["region"].astype(str).unique())
    ct_ix = {c: i for i, c in enumerate(celltypes)}
    rg_ix = {r: i for i, r in enumerate(regions)}

    sections = []
    for slide, k in SECTIONS:
        mask = (obs["slide_id"].astype(str) == slide).values
        idx = np.where(mask)[0]
        if idx.size > k:
            idx = RNG.choice(idx, size=k, replace=False)
        idx.sort()
        s = sp[idx]
        ct = obs["celltype"].astype(str).values[idx]
        rg = obs["region"].astype(str).values[idx]
        age = float(obs["age"].values[idx][0])
        mouse = str(obs["mouse_id"].astype(str).values[idx][0])
        # center + quantize to int (microns are fine at integer resolution)
        x = np.round(s[:, 0] - s[:, 0].mean()).astype(int)
        y = np.round(s[:, 1] - s[:, 1].mean()).astype(int)
        cells = [[int(x[i]), int(y[i]), ct_ix[ct[i]], rg_ix[rg[i]]] for i in range(idx.size)]
        sections.append({"slide": slide, "age": age, "mouse": mouse, "n": idx.size, "cells": cells})
        print(f"    section {slide}: {idx.size} cells, age {age}")

    # global composition (full dataset, not just sections)
    ct_counts = obs["celltype"].astype(str).value_counts().reindex(celltypes).fillna(0).astype(int)
    rg_counts = obs["region"].astype(str).value_counts().reindex(regions).fillna(0).astype(int)
    ages = (
        obs.groupby("mouse_id", observed=True)["age"].first().sort_values()
    )
    write(
        "spatial.json",
        {
            "n_cells_total": int(a.n_obs),
            "n_genes": int(a.n_vars),
            "n_mice": int(obs["mouse_id"].nunique()),
            "legend_celltype": celltypes,
            "legend_region": regions,
            "celltype_counts": [int(v) for v in ct_counts.values],
            "region_counts": [int(v) for v in rg_counts.values],
            "ages": [round(float(v), 1) for v in ages.values],
            "sections": sections,
        },
    )


def _num(v):
    try:
        f = float(v)
        return None if not np.isfinite(f) else f
    except (TypeError, ValueError):
        return None


def export_leaderboard() -> None:
    csv = ROOT / "results" / "canonical" / "results" / "tessera" / "route_b_adapter.csv"
    df = pd.read_csv(csv)
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "term": str(r["term"]),
                "ces": _num(r["ces"]),
                "rf": _num(r["rho_forward"]),
                "rr": _num(r["rho_reverse"]),
                "lo": _num(r.get("ci_low")),
                "hi": _num(r.get("ci_high")),
                "q": _num(r.get("qvalue")),
                "n": int(r["n_cells"]) if _num(r["n_cells"]) else 0,
                "pass": bool(r["passes_positive_forward"]),
            }
        )
    rows.sort(key=lambda d: (d["ces"] is None, -(d["ces"] or -9)))
    write("leaderboard.json", rows)


def export_clustered() -> None:
    csv = ROOT / "results" / "canonical" / "clustered_ces.csv"
    df = pd.read_csv(csv)
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "term": str(r["term"]),
                "ces": _num(r["ces"]),
                "lo": _num(r.get("ci_low")),
                "hi": _num(r.get("ci_high")),
                "nq": _num(r.get("qvalue")),  # naive q
                "cces": _num(r.get("cluster_ces")),
                "clo": _num(r.get("cluster_ci_low")),
                "chi": _num(r.get("cluster_ci_high")),
                "cq": _num(r.get("cluster_qvalue")),
                "k": _num(r.get("n_clusters")),
                "n": _num(r.get("naive_cells")),
            }
        )
    rows.sort(key=lambda d: (d["cces"] is None, -(d["cces"] or -9)))
    write("clustered.json", rows)


def export_celltype() -> None:
    csv = ROOT / "results" / "canonical" / "celltype_ces.csv"
    df = pd.read_csv(csv)
    rows = []
    for _, r in df.iterrows():
        ces = _num(r["ces"])
        if ces is None:
            continue  # under-powered cell
        rows.append(
            {
                "term": str(r["term"]),
                "ct": str(r["celltype"]),
                "ces": ces,
                "n": int(r["n_cells"]) if _num(r["n_cells"]) else 0,
                "pass": bool(r["passes_positive_forward"]),
            }
        )
    write("celltype.json", rows)


def export_response_curves() -> None:
    csv = ROOT / "results" / "canonical" / "response_curves.csv"
    df = pd.read_csv(csv)
    fwd_cols = [c for c in df.columns if c.startswith("fwd_")]
    rev_cols = [c for c in df.columns if c.startswith("rev_")]
    levels = [round(10 ** x, 2) for x in np.linspace(0, 1, len(fwd_cols))]
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "term": str(r["term"]),
                "n": int(r["n_cells"]) if _num(r["n_cells"]) else 0,
                "fwd": [_num(r[c]) for c in fwd_cols],
                "rev": [_num(r[c]) for c in rev_cols],
            }
        )
    write("response_curves.json", {"levels": levels, "curves": rows})


def export_repro() -> None:
    """fig2 reproducibility: per-term CES on the augmented test set vs the base test set."""
    aug_csv = ROOT / "results" / "canonical" / "results" / "tessera" / "route_b_adapter.csv"
    base_csv = ROOT / "results" / "canonical" / "route_b_base_test.csv"
    if not base_csv.exists():
        print("  (skip repro: no base csv)")
        return
    aug = pd.read_csv(aug_csv).set_index("term")
    base = pd.read_csv(base_csv).set_index("term")
    rows = []
    for term in aug.index.intersection(base.index):
        a = _num(aug.loc[term, "ces"])
        b = _num(base.loc[term, "ces"])
        n = aug.loc[term, "n_cells"]
        if a is None or b is None or not _num(n):
            continue
        rows.append({"term": str(term), "aug": a, "base": b, "n": int(n)})
    write("repro.json", rows)


def export_go_pairs() -> None:
    pdir = ROOT / "CausalInteractionBench" / "pairs"
    terms = sorted(
        {f.name[len("production_"):-4] for f in pdir.glob("production_*.csv")}
        & {f.name[len("response_"):-4] for f in pdir.glob("response_*.csv")}
    )
    rows = []
    for t in terms:
        prod = pd.read_csv(pdir / f"production_{t}.csv", header=None).values.flatten()
        resp = pd.read_csv(pdir / f"response_{t}.csv", header=None).values.flatten()
        rows.append({"term": t, "np": int(len(prod)), "nr": int(len(resp))})
    write("go_pairs.json", rows)


if __name__ == "__main__":
    print("exporting tessera web data -> public/data/")
    export_spatial()
    export_leaderboard()
    export_clustered()
    export_celltype()
    export_response_curves()
    export_repro()
    export_go_pairs()
    print("done.")
