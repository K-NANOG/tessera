"""Spatially-valid (cluster-robust) CES on a pre-trained SpatialProp model.

Scores every interaction with the naive (cell-as-unit) interval AND the cluster-robust interval
that treats the tissue REGION as the independent spatial unit, the pseudoreplication fix. Reports
how many interactions are naive-significant vs cluster-significant (the inflation). Reuses
``score_only`` setup; run with the SpatialProp environment installed.
"""

from __future__ import annotations

import argparse
import os
import time


def _log(m):
    print(f"[clust {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="tessera/data/aging_coronal.f32.h5ad")
    ap.add_argument("--bench", default="CausalInteractionBench")
    ap.add_argument("--augment-hop", type=int, default=0)
    ap.add_argument("--num-props", type=int, default=10)
    ap.add_argument("--min-cells-per-cluster", type=int, default=30)
    ap.add_argument("--out", default="results/canonical/clustered_ces.csv")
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
    from tessera.ces import run_benchmark_clustered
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

    regions, counts = np.unique(adapter.center_regions.astype(str), return_counts=True)
    _log(f"spatial clusters = regions ({len(regions)}): "
         + ", ".join(f"{r}={n}" for r, n in zip(regions, counts, strict=True)))

    bench = Benchmark(args.bench)
    _log(f"scoring {len(bench.terms)} interactions with cluster-robust inference ...")
    df = run_benchmark_clustered(
        adapter, bench, adapter.center_regions,
        levels=perturbation_grid(args.num_props), terms=bench.terms,
        min_cells_per_cluster=args.min_cells_per_cluster, calibrate_naive=True,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    scored = df[df["n_cells"] > 0] if "n_cells" in df else df
    naive_hits = (scored.get("qvalue", 1.0) < 0.05) & (scored["ces"] > 0)
    clus_hits = (scored.get("cluster_qvalue", 1.0) < 0.05) & (scored.get("cluster_ces", 0.0) > 0)
    mixed_hits = (scored.get("mixed_qvalue", 1.0) < 0.05) & (scored.get("mixed_ces", 0.0) > 0)
    naive_sig, clus_sig = int(naive_hits.sum()), int(clus_hits.sum())
    mixed_sig = int(mixed_hits.sum())
    if clus_sig:
        _log(f"naive-significant (q<0.05, CES>0): {naive_sig}; cluster-significant: {clus_sig} "
             f"→ inflation factor {naive_sig / clus_sig:.1f}x")
    else:
        _log(f"naive-significant: {naive_sig}; cluster-significant: {clus_sig}")
    # convergent validation: pseudobulk t vs NEBULA-class mixed model should agree
    agree = int((clus_hits == mixed_hits).sum())
    _log(f"mixed-significant (NEBULA-class): {mixed_sig}; "
         f"cluster<->mixed agreement: {agree}/{len(scored)} interactions")
    _log(f"wrote {len(df)} rows -> {args.out}")


if __name__ == "__main__":
    main()
