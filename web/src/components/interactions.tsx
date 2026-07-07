"use client";

import { Section, Kicker } from "@/components/primitives";
import { Leaderboard } from "@/components/viz/leaderboard";
import { CelltypeMatrix } from "@/components/viz/celltype-matrix";
import { useJson, type LeaderRow, type CelltypeRow } from "@/lib/viz";

export function Interactions() {
  const rows = useJson<LeaderRow[]>("/data/leaderboard.json");
  const ct = useJson<CelltypeRow[]>("/data/celltype.json");

  return (
    <Section
      id="interactions"
      index="05"
      title="Every interaction, scored"
      lead="The full 133 from the canonical run, graded by the clean harness. The immune and growth-factor terms lead with the forward-positive, reverse-negative shape, and the metabolites sink toward zero, which is correct, since a tidy gene set neither makes nor senses a small molecule the way it does a cytokine. Then comes the axis the release never produced, the same score split by receiver cell type."
    >
      <div className="grid grid-cols-1 gap-10 lg:grid-cols-[1fr_1fr]">
        <div>
          <Kicker>the 133 · canonical run · pos-forward mean 0.056</Kicker>
          <div className="mt-4">
            {rows ? (
              <Leaderboard rows={rows} />
            ) : (
              <div className="flex h-72 items-center justify-center border border-border bg-card font-mono text-xs text-muted-foreground">
                loading leaderboard…
              </div>
            )}
          </div>
        </div>

        <div>
          <Kicker>receiver-cell-type-resolved · absent upstream</Kicker>
          <h3 className="mt-3 text-lg font-bold uppercase tracking-tight">
            Which cell type carries the signal
          </h3>
          <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
            The model already labels every center cell, yet neither the eval nor the upstream code
            turns that into per-type CES. tessera does it by aggregation alone, with no GPU and no
            re-run.
          </p>
          <div className="mt-4">
            {ct ? (
              <CelltypeMatrix rows={ct} />
            ) : (
              <div className="flex h-72 items-center justify-center border border-border bg-card font-mono text-xs text-muted-foreground">
                loading cell-type matrix…
              </div>
            )}
          </div>
        </div>
      </div>
    </Section>
  );
}
