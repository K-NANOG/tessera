"use client";

import { Section, Kicker, Stat } from "@/components/primitives";
import { SpatialMap } from "@/components/viz/spatial-map";
import { GoLandscape } from "@/components/viz/go-landscape";
import { useJson, type Spatial, type GoPair, ctColor, rgColor } from "@/lib/viz";

const data_regions = ["CTX", "STR", "CC/ACO", "VEN"];

function CompositionBars({ data }: { data: Spatial }) {
  const total = data.celltype_counts.reduce((a, b) => a + b, 0);
  const rows = data.legend_celltype
    .map((name, i) => ({ name, n: data.celltype_counts[i] }))
    .sort((a, b) => b.n - a.n);
  const max = rows[0]?.n || 1;
  return (
    <div className="border border-border bg-card p-6">
      <Kicker>cell-type composition · full dataset</Kicker>
      <div className="mt-5 flex flex-col gap-1.5">
        {rows.map((r) => (
          <div key={r.name} className="grid grid-cols-[8.5rem_1fr_3.2rem] items-center gap-2">
            <span className="truncate font-mono text-[10px] text-muted-foreground">{r.name}</span>
            <div className="h-3 w-full bg-secondary">
              <div
                className="cb-grow-x h-full"
                style={{ width: `${(r.n / max) * 100}%`, background: ctColor(r.name) }}
              />
            </div>
            <span className="text-right font-mono text-[10px] tabular-nums text-muted-foreground">
              {((r.n / total) * 100).toFixed(1)}%
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function AgeAxis({ ages }: { ages: number[] }) {
  const min = 3, max = 35;
  return (
    <div className="border border-border bg-card p-6">
      <Kicker>aging axis · {ages.length} mice, {Math.min(...ages)}–{Math.max(...ages)} months</Kicker>
      <div className="relative mt-8 h-8">
        <div className="absolute top-1/2 h-px w-full -translate-y-1/2 bg-border" />
        {ages.map((a, i) => (
          <div
            key={i}
            className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rotate-45 border border-background"
            style={{
              left: `${((a - min) / (max - min)) * 100}%`,
              background: a < 12 ? "#5fa777" : a < 24 ? "#e8a33c" : "#2E5EFF",
            }}
            title={`${a} mo`}
          />
        ))}
      </div>
      <div className="mt-2 flex justify-between font-mono text-[10px] text-muted-foreground">
        <span>3 mo (young)</span>
        <span>aged →</span>
        <span>35 mo (old)</span>
      </div>
      <div className="mt-4 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[10px] text-muted-foreground">
        {data_regions.map((r) => (
          <span key={r} className="flex items-center gap-1.5">
            <span className="inline-block size-2 rounded-full" style={{ background: rgColor(r) }} />
            {r}
          </span>
        ))}
      </div>
    </div>
  );
}

export function Dataset() {
  const spatial = useJson<Spatial>("/data/spatial.json");
  const pairs = useJson<GoPair[]>("/data/go_pairs.json");

  return (
    <Section
      id="tissue"
      index="01"
      title="The tissue being graded"
      lead="CausalInteractionBench is scored on Sun's aging-brain coronal MERFISH, 1.45 million cells across 20 mice spanning the lifespan, each cell fixed in space with 300 measured genes. That panel is a keyhole. Of the 133 curated interactions, only 53 have both a sender and a receiver gene in view, and the other 80 fall outside it. Every CES below rests on this substrate."
    >
      {spatial ? (
        <>
          <div className="mb-12 grid grid-cols-2 gap-8 sm:grid-cols-4">
            <Stat value="1.45M" label="cells" sub="single-cell resolution" />
            <Stat value={String(spatial.n_genes)} label="genes / cell" sub="MERFISH panel" />
            <Stat value={String(spatial.legend_celltype.length)} label="cell types" tone="axle" />
            <Stat value={String(spatial.n_mice)} label="mice" sub="3.4 – 34.5 months" />
          </div>

          <SpatialMap data={spatial} />

          <p className="mt-4 text-xs leading-relaxed text-muted-foreground">
            These are two real coronal sections, the youngest and oldest animals in the cohort. Each
            dot is one cell at its measured position, and you can toggle the coloring between the 18
            cell types and the 4 anatomical regions. Those regions are the spatial replicate the
            calibration layer later leans on.
          </p>

          <div className="mt-10 grid grid-cols-1 gap-8 lg:grid-cols-2">
            <CompositionBars data={spatial} />
            <AgeAxis ages={spatial.ages} />
          </div>
        </>
      ) : (
        <div className="flex h-64 items-center justify-center border border-border bg-card font-mono text-xs text-muted-foreground">
          loading Sun&rsquo;s MERFISH atlas…
        </div>
      )}

      {/* the 133 GO pairs landscape */}
      <div className="mt-16">
        <Kicker>the benchmark itself · 133 GO-curated interactions</Kicker>
        <h3 className="mt-3 max-w-2xl text-xl font-bold uppercase tracking-tight">
          Each interaction is a pair of gene sets
        </h3>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-muted-foreground">
          Each pair joins a production set, the sender&rsquo;s synthesis and ligand genes, to a
          response set, the receiver&rsquo;s downstream genes, both read from Gene Ontology. tessera
          regenerates them from a pinned GO release at Jaccard 0.976 against the shipped pairs, so the
          benchmark can move past its July-2025 snapshot.
        </p>
        {pairs && <GoLandscape pairs={pairs} />}
      </div>
    </Section>
  );
}
