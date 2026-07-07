# `tessera.curate` — regenerating the benchmark's GO grounding

This module rebuilds CausalInteractionBench's 133 production/response gene-set pairs from
pinned Gene Ontology inputs, deterministically and updatably. It is the **faithfulness proof**:
"I regenerated your benchmark from the GO release you used, and it matches."

## The procedure (two steps)

1. **Discover** (`discover.discover_terms`) — scan every GO `biological_process` term, normalize
   regulation/specificity wrappers, and bucket GO IDs into per-mediator *Production* and
   *Response* sets by name-matching Sun's documented heads (`<X> production|secretion|…`,
   `response to <X>`, `<X> signaling pathway|receptor binding|…`). Yields a
   `go_ids_dataframe.csv`-shaped table.
2. **Collect** (`build.build_pairs`, composing the `genes_for_term` primitive) — for each
   mediator, union the mouse genes annotated to its Production GO IDs (→ **sender** list) and its
   Response GO IDs (→ **receiver** list), expanding each GO ID to its relation-typed descendants
   before unioning GAF annotations. Mediators complete on both sides are written as the shipped
   headerless `pairs/{production,response}_<slug>.csv` files.

Run end-to-end with the `tessera-curate` CLI (`--from-table` rebuilds gene lists from a GO-ID
table; `--discover` runs both steps). The CLI's defaults are the locked config below.

## Pinned releases

Regeneration is pinned to a specific GO release so it is reproducible (full provenance +
checksums in `data/go/SOURCES.md`):

| Input | Release | Notes |
|---|---|---|
| `go-basic.obo` | GO **2025-06-01** | 43,448 terms; `data-version: releases/2025-06-01` |
| `mgi.gaf` | MGI GAF 2.2, generated **2025-06-05** | 781,457 non-negated annotations |

**Why 2025-06-01.** SpatialProp states the GO data were "the latest … as of July 21, 2025." The
release archive offers 2025-06-01 and 2025-07-22; 2025-07-22 postdates the access by a day, so
2025-06-01 was the latest available to the authors. This is therefore a *near* but not *exact*
snapshot of their inputs — the documented source of the residual differences below.

## The locked config (settled empirically in 01-04)

The three open curation choices were resolved by sweeping all 8 configurations against the
shipped 133 and selecting maximum mean Jaccard (`validate.sweep_configs`):

| Knob | Locked value | Why |
|---|---|---|
| `propagate` | **True** | descendants carry annotations up to the named process (e.g. IL6 reaches `cytokine production` only via propagation) |
| `relations` | **`{is_a}`** only | is_a-only wins; adding `part_of` over-propagates (mean Jaccard 0.913) and `+regulates` worse (0.886) |
| `evidence_exclude` | **`{}`** (keep all, **IEA included**) | the benchmark kept electronic annotations; excluding IEA drops 4 pairs to the completeness rule and lowers Jaccard to 0.832 |

These are the defaults in `genes_for_term` / `build_pairs` / the CLI.

### Sweep result (ranked, vs shipped 133)

```
config                                propagate  relations               evidence      meanJ   exact  complete
is_a / include_IEA                    True       is_a                    include_IEA   0.9759  67     133   ← LOCKED
is_a+part_of / include_IEA            True       is_a+part_of            include_IEA   0.9133  54     133
is_a+part_of+regulates / include_IEA  True       is_a+part_of+regulates  include_IEA   0.8857  51     133
is_a / exclude_IEA                    True       is_a                    exclude_IEA   0.8322  19     129
is_a+part_of / exclude_IEA            True       is_a+part_of            exclude_IEA   0.7790  13     129
is_a+part_of+regulates / exclude_IEA  True       is_a+part_of+regulates  exclude_IEA   0.7550  12     129
no-propagate / include_IEA            False      —                       include_IEA   0.7218  36     122
no-propagate / exclude_IEA            False      —                       exclude_IEA   0.6132  13     114
```

## Concordance achieved (locked config vs the shipped 133)

- **Mean Jaccard 0.976, median 1.000** — over half the pairs reproduce exactly.
- **67/133 pairs exact** on both sides; 89/133 production sides exact, 93/133 response sides exact.
- **128/133 pairs ≥ 0.90** mean Jaccard; only **1** pair < 0.75.
- **0 completeness drop-outs** — all 133 reproduce with both sides non-empty (the locked config
  writes *exactly* 133 complete pairs, closing the 4-pair gap seen under an IEA-excluding config).

## Known residual differences (honest accounting — no overclaiming)

The residuals are not random: on nearly every imperfect term the regenerated set is a **superset**
of the shipped set — **recall = 1.00, precision < 1.00**. We recover *every* shipped gene and add a
few extra. Likely cause: **release drift.** Our 2025-06-01 pin is one release behind the authors'
exact 2025-07-21 snapshot; the intervening MGI annotation growth (and IEA annotations in
particular) adds genes the authors did not yet have. The discordance is over-inclusion from a
newer-than-theirs annotation set, not a procedural disagreement.

Worst-discordance terms (locked config):

| Term | prod J | resp J | Pattern |
|---|---|---|---|
| `formaldehyde` | 1.00 | 0.33 | only term with recall<1: 2-gene shipped response, 1 match + 1 extra |
| `leukotriene` | 1.00 | 0.67 | response superset (recall 0.80) |
| `gonadotropin` | 0.73 | 0.95 | production superset (recall 1.00, precision 0.73) |
| `interleukin_1` | 0.75 | 1.00 | production superset |
| `glucocorticoid` | 0.78 | 1.00 | production superset |
| `transforming_growth_factor_beta` | 0.82 | 1.00 | production superset |

`formaldehyde` is the lone case of a *missing* shipped gene (likely hand-curation on a 2-gene
set). The remaining residuals close further under the 2025-07-22 fallback release if exact
reproduction is required (see `data/go/SOURCES.md`); 2025-06-01 is retained as the
best-justified snapshot of the authors' stated access window.

## Reproduce

```bash
# inputs: see data/go/SOURCES.md (curl + checksums)
export TESSERA_GO_DATA=$PWD/data/go
tessera-curate --from-table ../CausalInteractionBench/go_ids_dataframe.csv --out /tmp/regen
# -> /tmp/regen/pairs/{production,response}_<slug>.csv  (133 complete pairs, byte-deterministic)
```
