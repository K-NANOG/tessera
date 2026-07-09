"""Receiver-cell-type-resolved CES on a pre-trained SpatialProp model.

Tests the SpatialProp paper's claim (Fig 4E) that CES is "generally consistent across cell
types": does any interaction localize its causal signal to a single receiver cell type? Reuses
``score_only`` setup; emits one row per (term, receiver celltype). Run with the SpatialProp environment installed.
"""

from __future__ import annotations

import argparse
import os
import time


def _log(m):
    print(f"[ctces {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="tessera/data/aging_coronal.f32.h5ad")
    ap.add_argument("--bench", default="CausalInteractionBench")
    ap.add_argument("--augment-hop", type=int, default=0)
    ap.add_argument("--num-props", type=int, default=10)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--terms", default=None, help="comma-separated subset (else all 133)")
    ap.add_argument("--calibrate", action="store_true", help="permutation p + Zou-2007 CI/group")
    ap.add_argument("--out", default="results/canonical/celltype_ces.csv")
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
    from tessera.ces import run_benchmark_by_celltype
    from tessera.io import Benchmark
    from tessera.perturb import perturbation_grid

    cfg = load_dataset_config()["aging_coronal"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _log(f"device={device} augment_hop(test)={args.augment_hop} min_cells={args.min_cells}")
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

    # sanity: the center-celltype extraction is container-validated only, confirm it here.
    cts, counts = np.unique(adapter.center_celltypes.astype(str), return_counts=True)
    _log(f"center celltypes ({len(cts)}): "
         + ", ".join(f"{c}={n}" for c, n in zip(cts, counts, strict=True)))

    bench = Benchmark(args.bench)
    term_list = args.terms.split(",") if args.terms else bench.terms
    _log(f"scoring {len(term_list)} interactions x celltype (calibrate={args.calibrate}) ...")
    df = run_benchmark_by_celltype(
        adapter, bench, adapter.center_celltypes,
        levels=perturbation_grid(args.num_props), terms=term_list,
        min_cells=args.min_cells, calibrate=args.calibrate,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    powered = df.dropna(subset=["ces"])
    _log(f"wrote {len(df)} (term,celltype) rows; {len(powered)} above min_cells -> {args.out}")


if __name__ == "__main__":
    main()
