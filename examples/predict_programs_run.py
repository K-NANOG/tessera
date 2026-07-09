"""Model-predicted response programs for the cytokine-specificity decoder (Step 1).

For each mappable cytokine interaction, perturb its sender (production) gene set in the
microenvironment and record SpatialProp's predicted per-gene change in the center cell, the
model's predicted response program over the 300-gene panel. Saves a (term x gene) matrix. Reuses
``score_only`` setup; run with the SpatialProp environment installed (base config, no GPU needed).
"""

from __future__ import annotations

import argparse
import os
import time


def _log(m):
    print(f"[prog {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="tessera/data/aging_coronal.f32.h5ad")
    ap.add_argument("--bench", default="CausalInteractionBench")
    ap.add_argument("--augment-hop", type=int, default=0)
    ap.add_argument("--num-props", type=int, default=10)
    ap.add_argument("--out", default="results/canonical/predicted_programs.csv")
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
    from tessera.external import INTERACTION_TO_CYTOKINE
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
    levels = perturbation_grid(args.num_props)

    bench = Benchmark(args.bench)
    terms = [t for t in bench.terms if t in INTERACTION_TO_CYTOKINE]
    _log(f"predicting response programs for {len(terms)} mappable cytokine interactions ...")
    rows = {}
    for t in terms:
        production, _response = bench.pairs(t)
        rows[t] = adapter.predict_response_program(production, levels, reduce="top")
        _log(f"  {t}")
    df = pd.DataFrame.from_dict(rows, orient="index", columns=list(adapter.gene_names))
    df.index.name = "term"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out)
    _log(f"wrote {df.shape[0]} programs x {df.shape[1]} genes -> {args.out}")


if __name__ == "__main__":
    main()
