"""Dump the test-set center-cell expression matrix (+ cell type, region) for local baselines.

The model-free linear / co-expression baselines (the Ahlmann-Eltze-style honest baseline for CES)
need only the expression matrix the model scored, not the model. This saves it once so the baseline
CES can be computed locally without a GPU environment.
"""

from __future__ import annotations

import argparse
import os


from _console import head


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="tessera/data/aging_coronal.f32.h5ad")
    ap.add_argument("--augment-hop", type=int, default=0)
    ap.add_argument("--out", default="results/canonical/test_expression.npz")
    args = ap.parse_args()

    import numpy as np
    import torch
    from spatial_gnn.datasets.spatial_dataset import SpatialAgingCellDataset
    from spatial_gnn.utils.dataset_utils import (
        create_dataloader_from_dataset,
        load_dataset_config,
        load_model_from_path,
    )

    from tessera.adapters.spatialprop import SpatialPropAdapter

    cfg = load_dataset_config()["aging_coronal"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        args.out,
        expression=adapter.actual_expression().astype("float32"),
        gene_names=np.asarray(adapter.gene_names),
        celltype=adapter.center_celltypes.astype(str),
        region=adapter.center_regions.astype(str),
    )
    head(f"wrote expression {adapter.actual_expression().shape} -> {args.out}")


if __name__ == "__main__":
    main()
