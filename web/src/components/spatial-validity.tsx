"use client";

import { Section } from "@/components/primitives";
import { ForestPlot } from "@/components/viz/forest-plot";
import { useJson, type ClusterRow } from "@/lib/viz";

export function SpatialValidity() {
  const rows = useJson<ClusterRow[]>("/data/clustered.json");

  return (
    <Section
      id="spatial-validity"
      index="08"
      title="The same fix, on real tissue"
      lead="Every measurable interaction on aging-coronal is scored twice, once with the naive cell-as-unit interval the public pipeline implies and once with the spatially-valid interval that makes the region the replicate. The point barely moves. The interval tells the truth."
    >
      <div className="grid grid-cols-1 gap-10 lg:grid-cols-[1.3fr_0.7fr]">
        <div>
          {rows ? (
            <ForestPlot rows={rows} />
          ) : (
            <div className="flex h-80 items-center justify-center border border-border bg-card font-mono text-xs text-muted-foreground">
              loading cluster-robust intervals…
            </div>
          )}
        </div>
        <div className="flex flex-col justify-center gap-6">
          <div className="border-l border-border pl-4">
            <div className="text-4xl font-bold tabular-nums tracking-tight md:text-5xl">
              naive
            </div>
            <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
              Pools thousands of spatially-correlated cells into one pair. The interval shrinks toward
              zero width, so significance is nearly automatic and nearly meaningless.
            </p>
          </div>
          <div className="border-l-2 border-[var(--accent-axle)] pl-4">
            <div className="text-4xl font-bold tabular-nums tracking-tight text-[var(--accent-axle)] md:text-5xl">
              cluster-robust
            </div>
            <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
              Collapses those cells to four real replicates (Squair 2021). The honest width is wide;
              only the intervals clear of zero survive. The correction can only deflate, never pad.
            </p>
          </div>
        </div>
      </div>
    </Section>
  );
}
