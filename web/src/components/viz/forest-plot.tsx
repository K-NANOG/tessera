"use client";

import { useMemo, useState } from "react";
import { type ClusterRow, prettyTerm, pct } from "@/lib/viz";
import { cn } from "@/lib/utils";

// Per-interaction: the naive (cell-as-unit) interval vs the spatially-valid (cluster-robust)
// interval, side by side. The naive whisker is hairline-tight; the cluster whisker is the honest
// width. Survival = cluster CI clear of zero.
export function ForestPlot({ rows }: { rows: ClusterRow[] }) {
  const [showCollapsed, setShowCollapsed] = useState(true);
  const LO = -0.25, HI = 0.6;
  const zero = pct(0, LO, HI);

  const scored = useMemo(
    () => rows.filter((r) => r.cces !== null && r.clo !== null && r.chi !== null),
    [rows],
  );
  // survival = BH-FDR over the cluster-robust p-values (q < 0.05), the canonical headline.
  const survives = (r: ClusterRow) => r.cq !== null && r.cq < 0.05;
  const naiveSig = (r: ClusterRow) => r.nq !== null && r.nq < 0.05;
  const view = useMemo(() => {
    const f = showCollapsed ? scored : scored.filter(survives);
    return [...f].sort((a, b) => (b.cces ?? 0) - (a.cces ?? 0));
  }, [scored, showCollapsed]);

  const nSurv = scored.filter(survives).length;
  const nNaive = scored.filter(naiveSig).length;

  return (
    <div className="border border-border bg-card">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
        <div className="flex items-center gap-4 font-mono text-[10px] uppercase tracking-[0.12em]">
          <span className="text-muted-foreground">
            naive sig <span className="text-foreground">{nNaive}</span>
          </span>
          <span className="text-[var(--accent-axle)]">→</span>
          <span className="text-muted-foreground">
            cluster-robust <span className="text-[var(--accent-axle)]">{nSurv}</span>
          </span>
        </div>
        <button
          onClick={() => setShowCollapsed((s) => !s)}
          className="px-3 py-1.5 font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground transition-colors hover:text-foreground"
        >
          {showCollapsed ? "show survivors only" : "show all measured"}
        </button>
      </div>

      {/* scale header */}
      <div className="flex items-center justify-between px-4 pt-3 font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
        <span>−0.25</span>
        <span>CES · naive ⟶ cluster-robust</span>
        <span>+0.60</span>
      </div>

      <div className="max-h-[30rem] overflow-y-auto px-4 pb-3">
        {view.map((r, i) => {
          const surv = survives(r);
          const nlo = pct(r.lo ?? 0, LO, HI), nhi = pct(r.hi ?? 0, LO, HI);
          const clo = pct(r.clo ?? 0, LO, HI), chi = pct(r.chi ?? 0, LO, HI);
          const cmid = pct(r.cces ?? 0, LO, HI);
          return (
            <div key={r.term} className="grid grid-cols-[8rem_1fr] items-center gap-2 py-2">
              <span className={cn("truncate font-mono text-[11px]", !surv && "text-muted-foreground")} title={r.term}>
                {prettyTerm(r.term)}
              </span>
              <div className="relative h-6">
                <div className="absolute top-0 bottom-0 w-px bg-border" style={{ left: `${zero}%` }} />
                {/* naive interval — thin, upper track */}
                <div
                  className="absolute top-[5px] h-px bg-muted-foreground/70"
                  style={{ left: `${nlo}%`, width: `${Math.max(0.5, nhi - nlo)}%` }}
                  title={`naive [${r.lo?.toFixed(2)}, ${r.hi?.toFixed(2)}]`}
                />
                <div className="absolute top-[3.5px] size-1 -translate-x-1/2 rounded-full bg-muted-foreground" style={{ left: `${pct(r.ces ?? 0, LO, HI)}%` }} />
                {/* cluster interval — bold, lower track */}
                <div
                  className={cn("cb-grow-x absolute bottom-[5px] h-[2px]", surv ? "bg-[var(--accent-axle)]" : "bg-muted-foreground/40")}
                  style={{ left: `${clo}%`, width: `${Math.max(0.5, chi - clo)}%`, animationDelay: `${Math.min(i * 24, 500)}ms` }}
                  title={`cluster [${r.clo?.toFixed(2)}, ${r.chi?.toFixed(2)}]`}
                />
                <div
                  className={cn("absolute bottom-[2px] size-2 -translate-x-1/2 rotate-45", surv ? "bg-[var(--accent-axle)]" : "bg-muted-foreground/60")}
                  style={{ left: `${cmid}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      <div className="flex items-center gap-5 border-t border-border px-4 py-2.5 font-mono text-[10px] text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-px w-4 bg-muted-foreground/70" /> naive (cell-as-unit)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-[2px] w-4 bg-[var(--accent-axle)]" /> cluster-robust (animal/region)
        </span>
      </div>
    </div>
  );
}
