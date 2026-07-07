"use client";

import { useMemo, useState } from "react";
import { type LeaderRow, prettyTerm, pct } from "@/lib/viz";
import { cn } from "@/lib/utils";

export function Leaderboard({ rows }: { rows: LeaderRow[] }) {
  const [posOnly, setPosOnly] = useState(true);
  const [hover, setHover] = useState<string | null>(null);

  const scored = useMemo(() => rows.filter((r) => r.ces !== null && r.n > 0), [rows]);
  const view = useMemo(() => {
    const f = posOnly ? scored.filter((r) => r.pass) : scored;
    return [...f].sort((a, b) => (b.ces ?? 0) - (a.ces ?? 0));
  }, [scored, posOnly]);

  const LO = -0.2, HI = 0.5;
  const zero = pct(0, LO, HI);
  const nPos = scored.filter((r) => r.pass).length;
  const mean =
    view.length > 0 ? view.reduce((a, r) => a + (r.ces ?? 0), 0) / view.length : 0;

  return (
    <div className="border border-border bg-card">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
        <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
          {view.length} interactions · mean CES{" "}
          <span className="text-foreground">{mean.toFixed(3)}</span>
        </div>
        <div className="flex items-center gap-1">
          {[
            { k: true, l: `positive-forward (${nPos})` },
            { k: false, l: `all scored (${scored.length})` },
          ].map((o) => (
            <button
              key={String(o.k)}
              onClick={() => setPosOnly(o.k)}
              className={cn(
                "px-3 py-1.5 font-mono text-[10px] uppercase tracking-[0.12em] transition-colors",
                posOnly === o.k ? "text-[var(--accent-axle)]" : "text-muted-foreground hover:text-foreground",
              )}
            >
              {o.l}
            </button>
          ))}
        </div>
      </div>

      <div className="max-h-[28rem] overflow-y-auto">
        <div className="px-4 py-2">
          {view.map((r, i) => {
            const v = r.ces ?? 0;
            const mid = pct(v, LO, HI);
            const isPos = v >= 0;
            const sig = r.q !== null && r.q < 0.05;
            return (
              <div
                key={r.term}
                className="grid grid-cols-[1.6rem_8.5rem_1fr_3rem] items-center gap-2 py-1"
                onMouseEnter={() => setHover(r.term)}
                onMouseLeave={() => setHover(null)}
              >
                <span className="text-right font-mono text-[10px] text-muted-foreground">{i + 1}</span>
                <span className="truncate font-mono text-[11px]" title={r.term}>
                  {prettyTerm(r.term)}
                </span>
                <div className="relative h-3.5">
                  <div className="absolute top-0 bottom-0 w-px bg-border" style={{ left: `${zero}%` }} />
                  <div
                    className={cn("cb-grow-x absolute top-0 h-full", isPos ? "bg-[var(--accent-axle)]" : "bg-muted-foreground/50")}
                    style={{
                      left: `${Math.min(zero, mid)}%`,
                      width: `${Math.abs(mid - zero)}%`,
                      transformOrigin: isPos ? "left" : "right",
                      animationDelay: `${Math.min(i * 18, 600)}ms`,
                      opacity: hover === null || hover === r.term ? 1 : 0.55,
                    }}
                  />
                </div>
                <span className="flex items-center justify-end gap-1 text-right font-mono text-[10px] tabular-nums">
                  {sig && <span className="size-1 rounded-full bg-[var(--accent-axle)]" title="q < 0.05" />}
                  {v >= 0 ? "+" : ""}
                  {v.toFixed(2)}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <div className="border-t border-border px-4 py-2.5 font-mono text-[10px] text-muted-foreground">
        {hover ? (
          (() => {
            const r = view.find((x) => x.term === hover)!;
            return (
              <span>
                {prettyTerm(r.term)} · ρ_fwd {r.rf?.toFixed(2)} · ρ_rev {r.rr?.toFixed(2)} · n=
                {r.n.toLocaleString()} cells{r.q !== null && ` · q=${r.q.toFixed(3)}`}
              </span>
            );
          })()
        ) : (
          <span>CES = ρ_forward − ρ_reverse · bar right of the line = directional signal · ● q&lt;0.05</span>
        )}
      </div>
    </div>
  );
}
