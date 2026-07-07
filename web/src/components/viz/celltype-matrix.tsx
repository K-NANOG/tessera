"use client";

import { useMemo, useState } from "react";
import { type CelltypeRow, prettyTerm } from "@/lib/viz";

// term × receiver-cell-type CES heatmap. Demonstrates the cell-type-resolved feature: which
// receiver type actually carries each interaction's signal. Real celltype_ces.csv.
export function CelltypeMatrix({ rows, topTerms = 16 }: { rows: CelltypeRow[]; topTerms?: number }) {
  const [hover, setHover] = useState<CelltypeRow | null>(null);

  const { terms, celltypes, grid } = useMemo(() => {
    // rank terms by their max CES across cell types; pick the top N most-resolved
    const byTerm = new Map<string, CelltypeRow[]>();
    for (const r of rows) {
      if (!byTerm.has(r.term)) byTerm.set(r.term, []);
      byTerm.get(r.term)!.push(r);
    }
    const termScore = [...byTerm.entries()]
      .map(([t, rs]) => ({ t, max: Math.max(...rs.map((r) => r.ces)) }))
      .sort((a, b) => b.max - a.max)
      .slice(0, topTerms)
      .map((x) => x.t);

    const ctSet = new Map<string, number>();
    for (const r of rows) if (termScore.includes(r.term)) ctSet.set(r.ct, (ctSet.get(r.ct) ?? 0) + 1);
    const cts = [...ctSet.entries()].sort((a, b) => b[1] - a[1]).map((x) => x[0]);

    const lookup = new Map<string, CelltypeRow>();
    for (const r of rows) lookup.set(`${r.term}|${r.ct}`, r);
    const g = termScore.map((t) => cts.map((c) => lookup.get(`${t}|${c}`) ?? null));
    return { terms: termScore, celltypes: cts, grid: g };
  }, [rows, topTerms]);

  // diverging-ish: magenta intensity for positive CES, grey for ~0/negative
  const cellColor = (v: number | null) => {
    if (v === null) return "var(--secondary)";
    if (v <= 0) return "var(--secondary)";
    const a = Math.min(1, v / 0.6);
    return `color-mix(in srgb, var(--accent-axle) ${Math.round(a * 100)}%, var(--card))`;
  };

  return (
    <div className="overflow-x-auto border border-border bg-card p-4">
      <div className="min-w-[640px]">
        <div className="flex">
          <div className="w-32 shrink-0" />
          <div className="grid flex-1" style={{ gridTemplateColumns: `repeat(${celltypes.length}, 1fr)` }}>
            {celltypes.map((c) => (
              <div key={c} className="px-0.5">
                <div className="origin-bottom-left translate-y-1 rotate-[-55deg] whitespace-nowrap font-mono text-[9px] text-muted-foreground" style={{ height: 56 }}>
                  {c}
                </div>
              </div>
            ))}
          </div>
        </div>
        {terms.map((t, ti) => (
          <div key={t} className="flex items-stretch">
            <div className="flex w-32 shrink-0 items-center truncate pr-2 font-mono text-[10px]" title={t}>
              {prettyTerm(t)}
            </div>
            <div className="grid flex-1 gap-px" style={{ gridTemplateColumns: `repeat(${celltypes.length}, 1fr)` }}>
              {grid[ti].map((cell, ci) => (
                <div
                  key={ci}
                  className="aspect-square min-h-4 border border-border/40"
                  style={{ background: cellColor(cell?.ces ?? null) }}
                  onMouseEnter={() => cell && setHover(cell)}
                  onMouseLeave={() => setHover(null)}
                  title={cell ? `${prettyTerm(cell.term)} → ${cell.ct}: CES ${cell.ces.toFixed(2)} (n=${cell.n})` : ""}
                />
              ))}
            </div>
          </div>
        ))}
      </div>
      <div className="mt-3 flex items-center justify-between font-mono text-[10px] text-muted-foreground">
        <span>
          {hover
            ? `${prettyTerm(hover.term)} → ${hover.ct} · CES ${hover.ces.toFixed(2)} · n=${hover.n}`
            : "receiver cell type → · darker = stronger directional response"}
        </span>
        <span className="flex items-center gap-1">
          0
          <span className="inline-block h-2 w-16" style={{ background: "linear-gradient(to right, var(--secondary), var(--accent-axle))" }} />
          0.6+
        </span>
      </div>
    </div>
  );
}
