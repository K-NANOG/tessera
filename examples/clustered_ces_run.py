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


from _console import make_log
_log = make_log("clust")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="tessera/data/aging_coronal.f32.h5ad")
    ap.add_argument("--bench", default="CausalInteractionBench")
    ap.add_argument("--augment-hop", type=int, default=0)
    ap.add_argument("--num-props", type=int, default=10)
    ap.add_argument("--min-cells-per-cluster", type=int, default=30)
    ap.add_argument("--out", default="results/canonical/clustered_ces.csv")
    ap.add_argument(
        "--animals-from-h5ad", default=None,
        help="h5ad whose obs carries mouse_id; defaults to --data. Recovering the animal turns the "
             "run into a crossed animal-by-region analysis. Pass --no-animals to skip.",
    )
    ap.add_argument("--animal-key", default="mouse_id")
    ap.add_argument("--no-animals", action="store_true", help="region-only, the original behaviour")
    ap.add_argument(
        "--primary", choices=("region", "animal"), default="region",
        help="which factor gets the one-way cluster interval; the other becomes the crossed second "
             "factor. Defaults to region so the output stays comparable with the published run.",
    )
    ap.add_argument(
        "--limit-terms", type=int, default=None,
        help="score only the first N interactions (timing probe, not a result)",
    )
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
    from tessera.replicate import crossing_table, labels_from_obs, obs_column_from_h5ad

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

    animals = None
    if not args.no_animals:
        # The built graphs carry the region but not the animal, since the dataset builder subsets by
        # mouse_id to pick a sample and then keeps only the barcode. Join that barcode back to obs.
        h5 = args.animals_from_h5ad or args.data
        animals = labels_from_obs(
            adapter.center_cell_ids, obs_column_from_h5ad(h5, args.animal_key)
        )
        # Cross-check the join independently: in this dataset the barcode suffix is the mouse id,
        # so a row-order misalignment, which would corrupt every interval, is caught right here.
        ids = adapter.center_cell_ids
        suffixes = np.array([str(c).rsplit("-", 1)[-1] for c in ids], dtype=object)
        if args.animal_key == "mouse_id" and not np.array_equal(
            animals.astype(str), suffixes.astype(str)
        ):
            raise SystemExit(
                "animal labels disagree with the barcode suffix: the obs join and the row order "
                "are inconsistent, so every interval would be wrong. Refusing to score."
            )
        a_lv, b_lv, table = crossing_table(animals, adapter.center_regions)
        _log(f"replicate design: {len(a_lv)} animals x {len(b_lv)} regions, "
             + ("fully crossed" if (table > 0).all() else "NOT fully crossed"))
        for lab, row in zip(a_lv, table, strict=True):
            cells = ", ".join(f"{r}={n}" for r, n in zip(b_lv, row, strict=True))
            _log(f"  animal {lab}: {cells}")

    if args.primary == "animal" and animals is not None:
        primary, second, p_name, s_name = animals, adapter.center_regions, "animal", "region"
    else:
        primary, second, p_name, s_name = adapter.center_regions, animals, "region", "animal"
    _log(f"one-way cluster unit = {p_name}"
         + (f"; crossed second factor = {s_name}" if second is not None else "; no second factor"))

    bench = Benchmark(args.bench)
    term_list = bench.terms[: args.limit_terms] if args.limit_terms else bench.terms
    _log(f"scoring {len(term_list)} interactions with cluster-robust inference ...")
    df = run_benchmark_clustered(
        adapter, bench, primary,
        levels=perturbation_grid(args.num_props), terms=term_list,
        min_cells_per_cluster=args.min_cells_per_cluster, calibrate_naive=True,
        center_clusters_b=second,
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
    if "crossed_qvalue" in scored:
        x_hits = (scored["crossed_qvalue"] < 0.05) & (scored["crossed_ces"] > 0)
        x_sig = int(x_hits.sum())
        conv = int(scored["crossed_converged"].sum())
        _log(f"crossed-significant ({p_name} x {s_name}): {x_sig}; "
             f"converged fits: {conv}/{len(scored)} (the rest report the wider one-way interval)")
        _log("survivors under the crossed model: "
             + (", ".join(scored.loc[x_hits, "term"].tolist()) or "(none)"))
    _log(f"wrote {len(df)} rows -> {args.out}")


if __name__ == "__main__":
    main()
