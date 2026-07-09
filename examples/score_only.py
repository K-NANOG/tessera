"""Score a *pre-trained* SpatialProp model through tessera, no retrain.

Loads a saved ``model.pth`` and runs Route B (the SpatialPropAdapter) over the benchmark at a
chosen test-set ``augment_hop``. Used to probe what drives the CES gap (e.g. base vs augmented
test) without the multi-hour training. Run with the SpatialProp environment installed.
"""

from __future__ import annotations

import argparse
import os
import time


def _log(m): print(f"[score {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to trained model.pth")
    ap.add_argument("--data", default="tessera/data/aging_coronal.f32.h5ad")
    ap.add_argument("--bench", default="CausalInteractionBench")
    ap.add_argument("--augment-hop", type=int, default=0, help="TEST-set augmentation hops")
    ap.add_argument("--num-props", type=int, default=10)
    ap.add_argument("--out", default="results/tessera/route_b_base_test.csv")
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
    from tessera.ces import run_benchmark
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
    _log("building adapter + scoring 133 interactions ...")
    adapter = SpatialPropAdapter(model, loader, gene_names=gene_names, device=device)
    bench = Benchmark(args.bench)
    df = run_benchmark(adapter, bench, levels=perturbation_grid(args.num_props),
                       terms=bench.terms, calibrate=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    ces = df["ces"].to_numpy(dtype=float)
    pos = df[df["rho_forward"] > 0]["ces"].to_numpy(dtype=float)
    _log(f"n={len(df)} n_pos_fwd={len(pos)} mean_CES(all)={np.nanmean(ces):.4f} "
         f"mean_CES(pos-fwd)={np.nanmean(pos):.4f} (published ~0.094) → {args.out}")


if __name__ == "__main__":
    main()
