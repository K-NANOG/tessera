"""End-to-end SpatialProp reproduction driver (requires the SpatialProp environment: torch + the spatial_gnn package).

Trains the SpatialProp GIN on aging-coronal per the repo's canonical config, then scores the
133 CausalInteractionBench interactions two ways and reconciles them to the published mean
CES ≈ 0.094:

  Route A (their pipeline → our aggregation): run ``run_go_causal_eval.py`` to emit raw
          normalized forward/reverse CSVs, then compute CES with ``tessera`` (raw sums,
          positive-forward filter, calibration). This isolates "is tessera's scorer
          faithful to their saved data?".
  Route B (our adapter end-to-end): drive the same trained GIN through
          ``SpatialPropAdapter`` + ``run_benchmark``. This isolates "does the harness,
          reusing their model, reproduce the number from scratch?".

Run inside the container, e.g.::

    docker run --rm --network=host -v "$PWD":/work -w /work \
      -e PYTHONPATH=/work/tessera/src:/work/spatial-prop/src \
      python tessera/examples/reproduce_spatialprop.py --debug

``--debug`` trains on one mouse / two terms / two epochs to validate the pipeline cheaply;
omit it for the full reproduction.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np


def _log(msg: str) -> None:
    print(f"[repro {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tessera/data/aging_coronal.h5ad")
    ap.add_argument("--bench", default="CausalInteractionBench",
                    help="CausalInteractionBench root (contains pairs/ + go_ids_dataframe.csv)")
    ap.add_argument("--exp-name", default="aging_coronal_repro")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--augment-hop", type=int, default=2,
                    help="graph-augmentation hops (canonical 2; 0 removes the memory blowup)")
    ap.add_argument("--max-terms", type=int, default=0, help="cap interactions scored (0 = all)")
    ap.add_argument("--num-props", type=int, default=10)
    ap.add_argument("--out", default="results/tessera", help="dir for per-route result CSVs")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--route", choices=["A", "B", "both"], default="both")
    args = ap.parse_args()

    import torch
    from spatial_gnn.api.perturbation_api import train_perturbation_model
    from spatial_gnn.utils.dataset_utils import load_dataset_config

    cfg = load_dataset_config()["aging_coronal"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _log(f"device={device} debug={args.debug} epochs={args.epochs}")

    t0 = time.time()
    _log("training SpatialProp GIN (canonical config) ...")
    test_loader, gene_names, (model, model_config, trained_path) = train_perturbation_model(
        dataset="aging_coronal",
        file_path=args.data,
        train_ids=cfg["train_ids"],
        test_ids=cfg["test_ids"],
        exp_name=args.exp_name,
        k_hop=2,
        augment_hop=args.augment_hop,
        center_celltypes="all",
        node_feature="expression",
        inject_feature="none",
        learning_rate=1e-4,
        loss="weightedl1",
        epochs=2 if args.debug else args.epochs,
        num_cells_per_ct_id=100,
        normalize_total=True,
        predict_celltype=False,
        pool="center",
        do_eval=False,
        device=device,
        debug=args.debug,
    )
    _log(f"training done in {time.time() - t0:.0f}s → {trained_path}")

    os.makedirs(args.out, exist_ok=True)
    if args.route in ("B", "both"):
        _route_b(model, test_loader, gene_names, args, device)
    if args.route in ("A", "both"):
        try:
            _route_a(trained_path, args)
        except Exception as e:  # noqa: BLE001, Route A is a cross-check; never lose Route B over it
            _log(f"Route A FAILED ({type(e).__name__}: {e}).")
            _log("Route A runs SpatialProp's run_go_causal_eval verbatim, which assumes CUDA "
                 "(perturb_by_multiplier defaults device='cuda'); it needs a GPU pod. "
                 "Route B already validates the harness on the same model.")


def _route_b(model, test_loader, gene_names, args, device) -> None:
    """Drive the trained GIN through the tessera adapter + benchmark."""
    from tessera.adapters.spatialprop import SpatialPropAdapter
    from tessera.ces import run_benchmark
    from tessera.io import Benchmark
    from tessera.perturb import perturbation_grid

    gene_names = np.char.upper(np.asarray(gene_names).astype(str))
    _log("Route B: building adapter over the trained model + test graphs ...")
    adapter = SpatialPropAdapter(model, test_loader, gene_names=gene_names, device=device)

    bench = Benchmark(args.bench)
    terms = _select_terms(bench.terms, args)
    levels = perturbation_grid(args.num_props)
    _log(f"Route B: scoring {len(terms)} interactions × {len(levels)} levels ...")
    t = time.time()
    df = run_benchmark(adapter, bench, levels=levels, terms=terms, calibrate=True)
    out = os.path.join(args.out, "route_b_adapter.csv")
    df.to_csv(out, index=False)
    _summarize(df, "Route B (adapter)", time.time() - t, out)


def _route_a(trained_path: str, args) -> None:
    """Run SpatialProp's own run_go_causal_eval, then score its saved CSVs with tessera."""
    import subprocess

    from tessera.adapters.spatialprop_results import score_results_dir

    base_path = os.path.dirname(os.path.abspath(args.data))
    pairs_path = os.path.join(os.path.abspath(args.bench), "pairs")
    cmd = [
        "python", "-m", "spatial_gnn.scripts.run_go_causal_eval",
        "--dataset", "aging_coronal", "--exp_name", args.exp_name, "--base_path", base_path,
        "--k_hop", "2", "--augment_hop", str(args.augment_hop), "--center_celltypes", "all",
        "--node_feature", "expression", "--inject_feature", "none",
        "--model_type", "model", "--model_path", trained_path,
        "--pairs_path", pairs_path, "--perturb_approach", "multiplier",
        "--num_props", str(args.num_props),
    ]
    if args.debug:
        cmd.append("--debug")
    _log("Route A: running SpatialProp run_go_causal_eval (their pipeline) ...")
    t = time.time()
    subprocess.run(cmd, check=True)

    results_root = os.path.join(
        "results", "go_causal_interaction_final", args.exp_name, "model"
    )
    savename = f"multiplier_{args.num_props}steps_model"
    _log(f"Route A: scoring their saved CSVs under {results_root} ...")
    df = score_results_dir(results_root, savename, calibrate=True)
    out = os.path.join(args.out, "route_a_their_csvs.csv")
    df.to_csv(out, index=False)
    _summarize(df, "Route A (their CSVs → tessera)", time.time() - t, out)


def _select_terms(all_terms, args):
    if args.debug:
        return all_terms[:2]
    if args.max_terms > 0:
        return all_terms[: args.max_terms]
    return all_terms


def _summarize(df, label: str, secs: float, out: str) -> None:
    ces = df["ces"].to_numpy(dtype=float) if "ces" in df and len(df) else np.array([])
    pos = df[df["rho_forward"] > 0]["ces"].to_numpy(dtype=float) if len(df) else np.array([])
    n_pos = int((df["rho_forward"] > 0).sum()) if len(df) else 0
    mean_all = float(np.nanmean(ces)) if ces.size else float("nan")
    mean_pos = float(np.nanmean(pos)) if pos.size else float("nan")
    _log(
        f"{label}: n={len(df)} n_pos_fwd={n_pos} "
        f"mean_CES(all)={mean_all:.4f} mean_CES(pos-fwd)={mean_pos:.4f} "
        f"(published ≈ 0.094)  [{secs:.0f}s → {out}]"
    )


if __name__ == "__main__":
    main()
