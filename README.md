<p align="center">
  <img src="assets/tessera-pipeline-demo.gif" alt="The tessera CES pipeline running on one interaction: the perturbation sweep climbs, the forward and reverse responses draw, the score lands, and the naive interval collapses to the spatially-valid one." width="820">
</p>

# tessera

![license](https://img.shields.io/badge/license-MIT-blue.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![tests](https://img.shields.io/badge/tests-223%20passing-brightgreen.svg)
![runtime deps](https://img.shields.io/badge/runtime%20deps-4-blue.svg)
![lint](https://img.shields.io/badge/lint-ruff-black.svg)
![status](https://img.shields.io/badge/status-alpha-orange.svg)

CausalInteractionBench ships 133 curated sender-to-receiver gene-set interactions as data, and it does not ship the code that scores a model on them. tessera is that code. It implements the Causality Enrichment Score for any spatial perturbation model behind one small interface, and it adds the interval, the null, and the multiple-testing correction the raw release never carried. The benchmark and the SpatialProp model it accompanies come from Sun, Buendia et al.

## The metric

CES reads whether one gene set drives another in a single direction. For each interaction you scale the sender gene set across a geometric grid, `10**linspace(0, 1, N)` on `[1, 10]`, and read the receiver's normalized response in the masked center cell, which gives `ρ_forward`. You then run the reverse, scaling the receiver and watching the sender, which gives `ρ_reverse`. CES is `ρ_forward` minus `ρ_reverse`. A symmetric coincidence moves both directions together and cancels to zero, so only a genuine one-way cause survives the subtraction.

Point a model at the benchmark and tessera returns one row per interaction, each with a CES, a confidence interval, a permutation p-value, and an FDR-adjusted q-value across all 133.

## Why the calibration matters

A bare CES number hides three statistical traps, and the raw release stepped into all of them.

Cells packed side by side in tissue share the same local chemistry, so their responses are correlated. Counting each cell as an independent draw is the pseudoreplication error (Squair 2021). In simulation under a true null it drives the false-positive rate to roughly 45%, about nine times nominal. tessera makes the region or the animal the replicate, either through a between-cluster interval (pseudobulk) or a random intercept (a NEBULA-class mixed model), and reports the two as an agreeing cross-check.

`ρ_forward` and `ρ_reverse` share the same perturbation grid, so they are dependent and overlapping, and the textbook interval for their difference is the wrong width. tessera attaches the Zou 2007 MOVER interval, the correct construction for the difference of two overlapping dependent correlations.

Real gene sets are co-regulated, so a null built from random genes is too easy to beat and inflates significance. tessera replaces it with an inter-gene-correlation-aware null, a CAMERA variance-inflation factor (Wu and Smyth 2012) alongside a rotation null (Langsrud 2005) that scrambles while preserving the correlation structure. Testing 133 interactions at once is then controlled with Benjamini-Hochberg.

## The grader grades itself

Before any real tissue, tessera scores generators whose answer is fixed by construction. A purely causal generator must return a positive CES, its mirror a negative one, and a blind model that ignores the perturbation must return exactly zero. A blind model that still scored above zero would prove the metric rewards noise. The suite also holds metamorphic properties: swapping sender and receiver flips the sign, rescaling every response by an increasing function leaves CES unchanged because the score reads rank, and shuffling the perturbation levels collapses it toward zero. All 223 tests run before the harness is allowed near real data, and several are property-based, drawing the edge cases rather than hand-picking them.

## Install

```bash
pip install -e .
# or, with uv
uv sync
```

The core runs on four numerical libraries: numpy, scipy, pandas, statsmodels. Optional extras cover GO-set regeneration (`curate`), a ligand-receptor baseline (`lr`), figures (`viz`), and external validation (`external`).

## Quickstart

Bridge a model by implementing one method, `predict_normalized_response`, which returns the receiver response over the level grid. Then hand tessera the model and the benchmark.

```python
from tessera.io import Benchmark
from tessera.ces import run_benchmark

bench = Benchmark.from_env()          # reads $TESSERA_DATA
results = run_benchmark(model, bench) # one calibrated row per interaction
results.to_dataframe().head()
```

The synthetic oracles in `tessera.oracles` let you exercise the whole pipeline with no data at all.

## Data

tessera does not vendor the benchmark. Point `TESSERA_DATA` at a local copy of the CausalInteractionBench `pairs/` directory, available at https://github.com/sunericd/CausalInteractionBench. The `curate` extra regenerates the pairs from a pinned Gene Ontology release at Jaccard 0.976 against the shipped set, so the benchmark can move past its 2025 snapshot.

## The web demo

`web/` holds a small Next.js application that runs the whole argument on real aging-coronal MERFISH: the perturbation sweep, the score landing, the naive interval collapsing to the spatially-valid one, the full leaderboard, and the survived-versus-died review. It is a static explanation of the science, driven from exported JSON. See `web/README` for how to run it.

## Reproducing the SpatialProp number

A faithful reproduction on the public aging-coronal data lands at a positive-forward mean CES near 0.056, against the published 0.094. The two are not like-for-like; they differ in conditioning and dataset, and the gene-set normalization was checked to match. Of the 133 interactions, 53 are measurable on the 300-gene panel, and 47 of those show the causal direction. The gap is a named open question rather than a claim that the benchmark is wrong.

## Layout

```
src/tessera/      the package: io, perturb, response, ces, calibration, oracles, baselines, aggregate, adapters, curate
tests/            223 tests: unit, metamorphic, property-based, oracle-driven
examples/         usage scripts: figures, clustered CES, cell-type CES, head-to-head calibration
web/              the Next.js explanation demo
```

## License and citation

Released under the MIT License. If you use tessera, please also cite the benchmark and model it grades, CausalInteractionBench and SpatialProp (Sun, Buendia et al.).
