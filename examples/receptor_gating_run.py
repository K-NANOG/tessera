"""Receptor-gating probe: does the model's predicted response track cognate-receptor expression?

For each ligand whose cognate receptor is in the 300-gene panel, perturb the ligand's sender set and
record, per center cell: the predicted response magnitude (L2 over the panel, EXCLUDING the receptor
gene so the test is not circular), the cell's actual cognate-receptor expression, its cell type, and
its tissue region. A pure-Python analysis then asks, within cell type and cluster-robust over
regions, whether response tracks receptor expression, a biochemical, tissue-agnostic, OOD-invariant
test of whether the model learned ligand-receptor specificity. Run with the SpatialProp environment (base
config, no GPU needed).
"""

from __future__ import annotations

import argparse
import os
import time

# ligand term -> cognate receptor gene(s) in the panel. The first 6 are "clean" (receptor not in the
# GO response set); the rest are valid because the receptor is excluded from the response readout.
LIGAND_RECEPTOR = {
    "type_ii_interferon": ["IFNGR1"],
    "type_i_interferon": ["IFNAR2"],
    "fibroblast_growth_factor": ["FGFR3"],
    "platelet_derived_growth_factor": ["PDGFRA"],
    "interleukin_2": ["IL2RA"],
    "dopamine": ["DRD1", "DRD2"],
    "interferon_alpha": ["IFNAR2"],
    "interferon_beta": ["IFNAR2"],
    "vascular_endothelial_growth_factor": ["FLT1"],
    "macrophage_colony_stimulating_factor": ["CSF1R"],
    "insulin": ["INSR"],
}


def _log(m):
    print(f"[recep {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="tessera/data/aging_coronal.f32.h5ad")
    ap.add_argument("--bench", default="CausalInteractionBench")
    ap.add_argument("--augment-hop", type=int, default=0)
    ap.add_argument("--num-props", type=int, default=10)
    ap.add_argument("--out", default="results/canonical/receptor_gating.csv")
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
    levels = perturbation_grid(args.num_props)

    expr = adapter.actual_expression()                 # (n_cells, n_genes) true expression
    celltypes = adapter.center_celltypes
    regions = adapter.center_regions
    name_to_idx = {g: i for i, g in enumerate(adapter.gene_names)}

    bench = Benchmark(args.bench)
    frames = []
    for t, receptors in LIGAND_RECEPTOR.items():
        if t not in bench.terms:
            _log(f"  skip {t} (absent)")
            continue
        recidx = [name_to_idx[r] for r in receptors if r in name_to_idx]
        if not recidx:
            _log(f"  skip {t} (receptor not in panel)")
            continue
        production = bench.pairs(t)[0]
        delta = adapter.predict_delta_percell(production, levels)   # (n_cells, n_genes)
        readout = delta.copy()
        readout[:, recidx] = 0.0                       # exclude receptor gene -> non-circular
        magnitude = np.linalg.norm(readout, axis=1)
        receptor_expr = expr[:, recidx].sum(axis=1)
        frames.append(pd.DataFrame({
            "ligand": t, "receptor": "+".join(receptors),
            "response_magnitude": magnitude, "receptor_expr": receptor_expr,
            "celltype": celltypes.astype(str), "region": regions.astype(str),
        }))
        _log(f"  {t} ({'+'.join(receptors)}): n={len(magnitude)} "
             f"receptor+ cells={int((receptor_expr > 0).sum())}")

    out = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    _log(f"wrote {len(out)} rows ({out['ligand'].nunique()} ligands) -> {args.out}")


if __name__ == "__main__":
    main()
