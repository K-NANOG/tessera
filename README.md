<p align="center">
  <img src="assets/tessera-pipeline-demo.gif" alt="The tessera CES pipeline running on one interaction: the perturbation sweep climbs, the forward and reverse responses draw, the score lands, and the naive interval collapses to the spatially-valid one." width="820">
</p>

# tessera

![license](https://img.shields.io/badge/license-MIT-blue.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![tests](https://img.shields.io/badge/tests-221-blue.svg)
![runtime deps](https://img.shields.io/badge/runtime%20deps-4-blue.svg)
![lint](https://img.shields.io/badge/lint-ruff-black.svg)
![status](https://img.shields.io/badge/status-alpha-orange.svg)

CausalInteractionBench ships 133 curated sender-to-receiver gene-set interactions as data, and the Causality Enrichment Score that grades a model on them exists as analysis code welded to SpatialProp, the network it accompanied, so the number can be recomputed for that model and for no other. tessera lifts the score off the model. It implements CES for any spatial perturbation model behind one small interface, and wraps it in the interval, the null and the multiple-testing correction a bare CES number needs. The benchmark and the SpatialProp model it accompanies come from sun, buendia, brunet and zou [1,2].

## The metric

CES reads whether one gene set drives another in a single direction. For each interaction you scale the sender gene set across a geometric grid, `10**linspace(0, 1, N)` on `[1, 10]`, and read the receiver's normalized response in the masked center cell, which gives `ρ_forward`. You then run the reverse, scaling the receiver and watching the sender, which gives `ρ_reverse`. CES is `ρ_forward` minus `ρ_reverse`. A symmetric coincidence moves both directions together and cancels to zero, so only a genuine one-way cause survives the subtraction.

Point a model at the benchmark and tessera returns one row per interaction, each with a CES, a confidence interval, a permutation p-value, and an FDR-adjusted q-value across all 133. That default row takes the cell as the replicate; the region-level estimators below are opt-in and need per-cell cluster labels.

## Why the calibration matters

A bare CES number hides three statistical traps.

Sun and co-authors already make this argument one layer down in TISSUE [3], since an imputed expression value carried into a downstream test without its uncertainty yields findings that read as significant and are not, so the estimator there is wrapped in a calibration layer before anything is inferred from it; tessera applies the same requirement to CES. The machinery differs, conformal intervals on a predicted expression value there against a rank-correlation contrast here, so what carries over is the obligation and not the construction.

Cells packed side by side in tissue share the same local chemistry, so their responses are correlated. Counting each cell as an independent draw is the pseudoreplication error squair and co-authors named [4]. In simulation under a true null it drives the false-positive rate to roughly 45%, about nine times nominal. tessera makes the region the replicate, either through a between-cluster interval (pseudobulk) or a random intercept in the manner of NEBULA [5], and reports the two together. When the mixed fit degenerates it falls back to the pseudobulk standard error and reports `converged=False`, so the two agree by construction in that branch and agreement counts as a check only when that flag is true.

The animal is the better unit, and on this substrate it is not a substitute for the region but a second factor beside it. The built graphs carry the region and not the animal, because the dataset builder subsets cells by `mouse_id` to choose a sample and then keeps only the barcode, so the animal is one join away rather than absent: `labels_from_obs` recovers it from `AnnData.obs`, against datasets already on disk and with no rebuild. Recovering it shows the aging-coronal test split to be a *crossed* design, four animals by four regions with every region sampled in every animal, which means clustering on region leaves the between-animal variance in the residual and clustering on animal leaves the between-region variance there. `crossed_ces_inference` fits both as crossed random intercepts and reports each variance component, so the two sources are separated rather than confounded; `crossing_table` is the diagnostic to run first, since on a nested design the one-way estimators are better conditioned. A fit that does not converge abstains, reporting its interval with a NaN p-value, because the one-way intervals that would otherwise stand in for it are narrower than the crossed interval and so understate the uncertainty.

Scoring the benchmark under each choice of replicate gives 28 interactions at q<0.05 with the cell as the unit, 11 with the region, 20 with the animal, and 2 under the crossed model. Those counts are not mutually comparable and should not be read as a series: the region and animal rows use one CES per level from pooled points, while the crossed row models the per-cell CES, and the same region factor gives 5 rather than 11 under the per-cell estimand. Most of the distance between 11 and 2 is the change of estimand, not the crossing.

What the counts do support is a statement about resolution. At four levels per factor, df is 3, and survival at rank 2 of 43 needs a CES near 0.8, roughly 40% of the statistic's theoretical range. This benchmark supports aggregate statements about CES; it does not support per-interaction significance, and a count that shrinks under a better-specified model is evidence about the design's power rather than about which interactions are real.

Three limits are worth stating plainly, since each was found by attacking an earlier version of this section. The animal count equals the region count at four, so this buys the correct unit and not more power. In this split each animal is on its own slide and sits at a different age, so animal, slide, batch and age are perfectly aliased and the component is the unit of processing rather than the biological replicate; the parent design puts two mice of different ages on every slide, so adding the slide-mates would separate them. And the regions differ sharply in cell-type composition, VEN being 94% ependymal, NSC and neuroblast, so a between-region variance component is substantially a between-cell-type term and must not be read as spatial biology.

`ρ_forward` and `ρ_reverse` share the same perturbation grid, so they are dependent and overlapping, and the textbook interval for their difference is the wrong width. tessera attaches the MOVER interval of zou [6], the correct construction for the difference of two overlapping dependent correlations.

Real gene sets are co-regulated, so a null built from random genes is too easy to beat and inflates significance. The shipped p-value avoids that null rather than correcting it, permuting the perturbation levels while the gene sets stay fixed, so what is tested is whether the response tracks the level. That permutation runs over the pooled rows, so it inherits the cell-as-unit count and stays anticonservative under the spatial correlation above; the replicate correction is the separate repair for that, and the two do different jobs. Correlation-aware alternatives ship as functions, a CAMERA variance-inflation factor after wu and smyth [7] and a rotation null after langsrud [8] that scrambles while preserving the correlation structure, and neither is wired into the default pipeline. Testing 133 interactions at once is then controlled with benjamini-hochberg, which the sweep itself warrants since every one of the pre-specified 133 is scored, whereas a handful of hypotheses chosen by hand would not call for the correction.

## The grader grades itself

Before any real tissue, tessera scores generators whose answer is fixed by construction. A purely causal generator must return a positive CES, its mirror a negative one, and a blind model that ignores the perturbation must return exactly zero. A blind model that still scored above zero would prove the metric rewards noise. The suite also holds metamorphic properties: swapping sender and receiver flips the sign, rescaling every response by an increasing function leaves CES unchanged because the score reads rank, and shuffling the perturbation levels collapses it toward zero. All 221 tests run before the harness is allowed near real data, 165 of them needing no data present at all, and several are property-based, drawing the edge cases rather than hand-picking them.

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
results = run_benchmark(model, bench) # one row per interaction, cell as replicate
results.to_dataframe().head()
```

The synthetic oracles in `tessera.oracles` let you exercise the whole pipeline with no data at all.

## Data

tessera does not vendor the benchmark. Point `TESSERA_DATA` at a local copy of the CausalInteractionBench `pairs/` directory, available at https://github.com/sunericd/CausalInteractionBench. The `curate` extra regenerates the pairs from a pinned Gene Ontology release at jaccard 0.976 against the shipped set, so the benchmark can move past its 2025 snapshot.

## The web demo

`web/` holds a small Next.js application that runs the whole argument on real aging-coronal MERFISH: the perturbation sweep, the score landing, the naive interval collapsing to the spatially-valid one, the full leaderboard, and the survived-versus-died review. It is a static explanation of the science, driven from exported JSON. See `web/README` for how to run it.

## Reproducing the SpatialProp number

A faithful reproduction on the public aging-coronal data lands at a positive-forward mean CES near 0.056, against the published 0.094. The two are not like-for-like; they differ in conditioning and dataset, and the gene-set normalization was checked to match. Of the 133 interactions, 53 are measurable on the 300-gene panel, and 47 of those show the causal direction. The gap is a named open question rather than a claim that the benchmark is wrong.

## Layout

```
src/tessera/      the package: io, perturb, response, ces, calibration, oracles, baselines, aggregate, adapters, curate
tests/            221 tests: unit, metamorphic, property-based, oracle-driven
examples/         usage scripts: figures, clustered CES, cell-type CES, head-to-head calibration
web/              the Next.js explanation demo
```

## License and citation

Released under the MIT License. If you use tessera, please also cite the benchmark and model it grades, CausalInteractionBench and SpatialProp [1,2].

## References

[1] sun and buendia, causalinteractionbench, the 133 curated sender-to-receiver gene-set pairs, https://github.com/sunericd/CausalInteractionBench

[2] sun, buendia, brunet and zou, spatialprop, tissue perturbation modeling with spatially resolved single-cell transcriptomics, https://doi.org/10.64898/2025.11.30.691355

[3] sun, ma, navarro negredo, brunet and zou, TISSUE, uncertainty-calibrated prediction of single-cell spatial transcriptomics, https://doi.org/10.1038/s41592-024-02184-y

[4] squair and co-authors, confronting false discoveries in single-cell differential expression, https://doi.org/10.1038/s41467-021-25960-2

[5] he and co-authors, NEBULA, a fast negative binomial mixed model for large-scale multi-subject single-cell data, https://doi.org/10.1038/s42003-021-02146-6

[6] zou, toward using confidence intervals to compare correlations, https://doi.org/10.1037/1082-989X.12.4.399

[7] wu and smyth, CAMERA, a competitive gene set test accounting for inter-gene correlation, https://doi.org/10.1093/nar/gks461

[8] langsrud, rotation tests, https://doi.org/10.1007/s11222-005-4789-5
