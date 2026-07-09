"""Head-to-head calibration of three CES inference methods.

The question CausalInteractionBench never asks: *is the significance of a CES honest when cells
in a tissue are spatially autocorrelated?* The public pipeline pools every cell across every
animal into one Spearman pair, the textbook pseudoreplication failure (Squair et al. 2021). This
script measures, by simulation, what that costs and whether the fixes work, on three methods that
all consume the **real shipped tessera functions** through one identical decision rule
(one-sided 95% lower confidence bound > 0  <=>  one-sided alpha = 0.05):

  1. naive, cell-as-unit Zou-2007 interval        (calibration.zou2007_difference_ci)
  2. pseudobulk, cluster as the unit, between-cluster t (calibration.cluster_ces_inference)
  3. mixed, per-cell CES, cluster random intercept (calibration.mixed_ces_inference)

Two regimes:
  * NULL   (mu = 0): no true causal asymmetry, but cells within a cluster share a slope offset.
                     A calibrated method rejects ~5% of the time; the naive test rejects far more.
  * SIGNAL (mu > 0): a real forward asymmetry present in every cluster -> measure POWER.

Two cluster layouts, each with G=4 (the real aging-coronal data has 4 brain regions / 4 mice):
  * balanced, equal cells per cluster
  * unbalanced, sizes ~ the real regions (CTX/STR/VEN/CC-ACO), where pseudobulk's equal-weight
                   assumption is wrong and the mixed model's size-weighting should help.

Pure-Python + numpy + statsmodels; no GPU, no real data. Run:
    uv run python examples/headtohead_calibration.py --reps 400
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from tessera.calibration import (
    cluster_ces_inference,
    mixed_ces_inference,
    zou2007_difference_ci,
)
from tessera.ces import ces_from_arrays

# one-sided alpha = 0.05  <=>  the 5% lower tail  <=>  a two-sided (1 - 2*alpha) = 0.90 interval
ALPHA = 0.05
CONF = 1.0 - 2.0 * ALPHA  # 0.90; reject when the lower bound clears 0

# real aging-coronal region sizes (cells): CTX, STR, VEN, CC/ACO -> used for the unbalanced layout
REAL_REGION_CELLS = (2814, 2212, 778, 593)


from _console import head as _hprint


def simulate(sizes, *, n_levels=10, mu=0.0, tau=0.15, cell_sd=0.05, obs_sd=0.05, seed=0):
    """Generate (prop, fwd, rev, cluster, cell) for clusters of the given per-cluster cell counts.

    Within a cluster all cells share a forward- and reverse-slope offset drawn ~N(0, tau^2) (the
    spatial autocorrelation that pseudoreplication ignores). ``mu`` shifts only the forward slope
    -> a genuine causal asymmetry when mu>0, none when mu=0. Levels are 1..10 (matching the bench).
    """
    rng = np.random.default_rng(seed)
    levels = np.power(10.0, np.linspace(0.0, 1.0, n_levels))
    lev_c = levels - levels.mean()
    P, F, R, CL, CE = [], [], [], [], []
    uid = 0
    for g, n_cells in enumerate(sizes):
        df_g = rng.normal(0.0, tau)  # cluster-shared forward-slope offset
        dr_g = rng.normal(0.0, tau)  # cluster-shared reverse-slope offset
        for _ in range(int(n_cells)):
            sf = mu + df_g + rng.normal(0.0, cell_sd)  # forward slope (signal lives here)
            sr = dr_g + rng.normal(0.0, cell_sd)       # reverse slope (no signal)
            P.append(levels)
            F.append(1.0 + sf * lev_c + rng.normal(0.0, obs_sd, n_levels))
            R.append(1.0 + sr * lev_c + rng.normal(0.0, obs_sd, n_levels))
            CL.append(np.full(n_levels, g, dtype=object))
            CE.append(np.full(n_levels, uid, dtype=object))
            uid += 1
    return (
        np.concatenate(P), np.concatenate(F), np.concatenate(R),
        np.concatenate(CL), np.concatenate(CE),
    )


def _reject_naive(prop, fwd, rev) -> bool:
    res = ces_from_arrays(prop, fwd, rev)
    if res.n_points <= 3:
        return False
    ci = zou2007_difference_ci(
        res.rho_forward, res.rho_reverse, res.corr_fwd_rev, res.n_points, conf=CONF
    )
    return ci.low > 0.0


def _reject_pseudobulk(prop, fwd, rev, cluster) -> bool:
    ci = cluster_ces_inference(prop, fwd, rev, cluster, conf=CONF, alternative="greater")
    return np.isfinite(ci.low) and ci.low > 0.0


def _reject_mixed(prop, fwd, rev, cluster, cell) -> bool:
    ci = mixed_ces_inference(prop, fwd, rev, cluster, cell, conf=CONF, alternative="greater")
    return np.isfinite(ci.low) and ci.low > 0.0


def run_cell(sizes, *, mu, reps, base_seed):
    """Rejection rate of each method over ``reps`` simulated datasets (one regime x layout)."""
    rej = {"naive": 0, "pseudobulk": 0, "mixed": 0}
    for r in range(reps):
        prop, fwd, rev, cl, ce = simulate(sizes, mu=mu, seed=base_seed + r)
        rej["naive"] += _reject_naive(prop, fwd, rev)
        rej["pseudobulk"] += _reject_pseudobulk(prop, fwd, rev, cl)
        rej["mixed"] += _reject_mixed(prop, fwd, rev, cl, ce)
    return {m: rej[m] / reps for m in rej}


def gsweep(*, reps, mu, cells_per_cluster=40):
    """Power (and null FPR) of the two calibrated methods as the number of clusters G grows.

    The pseudobulk t and the mixed model agree at the tiny G real tissue has; the mixed model's
    use of within-cluster information should let it pull ahead in power as G (and thus df) grows,
    while both stay calibrated. Reports pseudobulk vs mixed only (naive is already shown to fail).
    """
    _hprint(f"\nG-sweep: power vs number of clusters  (balanced, {cells_per_cluster} cells/cluster, "
          f"reps={reps}, mu={mu})")
    head = f"{'G':>4}{'pseudobulk FPR':>16}{'mixed FPR':>12}{'pseudobulk pow':>16}{'mixed pow':>12}"
    print(head)
    print("-" * len(head))
    for g in (4, 8, 16, 32):
        sizes = [cells_per_cluster] * g
        nul = run_cell(sizes, mu=0.0, reps=reps, base_seed=1000 + g)
        sig = run_cell(sizes, mu=mu, reps=reps, base_seed=5000 + g)
        print(f"{g:>4}{nul['pseudobulk']:>16.3f}{nul['mixed']:>12.3f}"
              f"{sig['pseudobulk']:>16.3f}{sig['mixed']:>12.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=400, help="simulated datasets per cell")
    ap.add_argument("--gsweep", action="store_true", help="also run the power-vs-G sweep")
    ap.add_argument("--mu", type=float, default=0.30, help="forward-slope shift for SIGNAL regime")
    ap.add_argument("--scale", type=float, default=0.05,
                    help="scale real region sizes (0.05 -> ~[141,111,39,30] cells; keeps it fast)")
    ap.add_argument("--out", type=str, default="results/headtohead_calibration.csv")
    args = ap.parse_args()

    unbalanced = tuple(max(10, round(n * args.scale)) for n in REAL_REGION_CELLS)
    n_eq = round(sum(unbalanced) / len(unbalanced))
    balanced = tuple([n_eq] * len(unbalanced))

    layouts = {"balanced": balanced, "unbalanced": unbalanced}
    regimes = {"NULL (mu=0)": 0.0, f"SIGNAL (mu={args.mu})": args.mu}

    _hprint(f"\nHead-to-head CES inference calibration  (G=4 clusters, reps={args.reps}, "
          f"one-sided alpha={ALPHA})")
    print(f"  balanced sizes   = {balanced}")
    print(f"  unbalanced sizes = {unbalanced}   (real CTX/STR/VEN/CC-ACO x {args.scale})\n")

    header = f"{'regime':<20}{'layout':<13}{'naive':>10}{'pseudobulk':>13}{'mixed':>10}"
    print(header)
    print("-" * len(header))

    rows = []
    for rname, mu in regimes.items():
        for lname, sizes in layouts.items():
            out = run_cell(sizes, mu=mu, reps=args.reps, base_seed=hash((rname, lname)) % 100000)
            metric = "FPR" if mu == 0.0 else "power"
            print(f"{rname:<20}{lname:<13}{out['naive']:>10.3f}{out['pseudobulk']:>13.3f}"
                  f"{out['mixed']:>10.3f}")
            rows.append({"regime": rname, "metric": metric, "layout": lname, **out})
        print()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        cols = ["regime", "metric", "layout", "naive", "pseudobulk", "mixed"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print("Read: under NULL a calibrated method holds rejection near alpha=0.05; naive should")
    print("      be inflated (pseudoreplication). Under SIGNAL, higher is better if calibrated.")
    _hprint(f"\nwrote {args.out}")

    if args.gsweep:
        gsweep(reps=args.reps, mu=args.mu)


if __name__ == "__main__":
    main()
