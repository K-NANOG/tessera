"""Capture per-interaction response curves from a pre-trained SpatialProp model.

For each of the 133 interactions, run the adapter's perturbation sweep and record the *mean*
normalized forward and reverse response across center cells, at every perturbation level. The
resulting (interaction x 2*levels) table is the model-behaviour feature for response-profile
similarity (which interactions respond alike), as opposed to gene-set-membership similarity.

Run with the SpatialProp environment installed, same setup as ``score_only.py``. No retraining.
"""

from __future__ import annotations

import argparse
import os
import time


def _log(m):
    print(f"[curves {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="tessera/data/aging_coronal.f32.h5ad")
    ap.add_argument("--bench", default="CausalInteractionBench")
    ap.add_argument("--augment-hop", type=int, default=0)
    ap.add_argument("--num-props", type=int, default=10)
    ap.add_argument("--out", default="results/canonical/response_curves.csv")
    args = ap.parse_args()

    import numpy as np
    import pandas as pd
    import torch
    from spatial_gnn.datasets.spatial_dataset import SpatialAgingCellDataset
    from spatial_gnn.utils.dataset_utils import (
        create_dataloader_from_dataset,
        load_dataset_config,
        load_model_from_path,
    )

    from tessera.adapters.spatialprop import SpatialPropAdapter
    from tessera.io import Benchmark
    from tessera.perturb import perturbation_grid

    cfg = load_dataset_config()["aging_coronal"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _log(f"device={device} augment_hop(test)={args.augment_hop}")
    cti = {ct: i for i, ct in enumerate(cfg["celltypes"])}
    test = SpatialAgingCellDataset(
        dataset_prefix="aging_coronal", subfolder_name=f"test_ah{args.augment_hop}",
        target="expression", node_feature="expression", inject_feature=None,
        k_hop=2, augment_hop=args.augment_hop, num_cells_per_ct_id=100,
        center_celltypes="all", use_ids=cfg["test_ids"], raw_filepaths=[args.data],
        celltypes_to_index=cti, normalize_total=True, overwrite=False, use_mp=False,
    )
    test.process()
    _, loader = create_dataloader_from_dataset(
        test, batch_size=512, shuffle=False, num_workers=0,
        pin_memory=False, persistent_workers=False,
    )
    model, _ = load_model_from_path(args.model, device)
    gene_names = np.char.upper(np.asarray(test.gene_names).astype(str))
    adapter = SpatialPropAdapter(model, loader, gene_names=gene_names, device=device)
    bench = Benchmark(args.bench)
    levels = perturbation_grid(args.num_props)
    _log(f"sweeping {len(bench.terms)} interactions for response curves ...")

    rows = []
    for t in bench.terms:
        prod, resp = bench.pairs(t)
        fwd = np.asarray(adapter.predict_normalized_response(prod, resp, levels), dtype=float)
        rev = np.asarray(adapter.predict_normalized_response(resp, prod, levels), dtype=float)
        valid = np.all(np.isfinite(fwd), axis=1) & np.all(np.isfinite(rev), axis=1)
        if not valid.any():
            continue
        cf = np.nanmean(fwd[valid], axis=0)
        cr = np.nanmean(rev[valid], axis=0)
        row = {"term": t, "n_cells": int(valid.sum())}
        for i in range(len(levels)):
            row[f"fwd_{i + 1:02d}"] = float(cf[i])
            row[f"rev_{i + 1:02d}"] = float(cr[i])
        rows.append(row)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    _log(f"wrote {len(df)} interactions x {len(levels)} levels (fwd+rev) -> {args.out}")


if __name__ == "__main__":
    main()
