"use client";

import { useState } from "react";
import { type GoPair, prettyTerm } from "@/lib/viz";

// log-scaled scatter of production-set vs response-set gene counts, one dot per interaction.
export function GoLandscape({ pairs }: { pairs: GoPair[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 720, H = 360, P = 44;
  const lg = (v: number) => Math.log10(Math.max(1, v));
  const maxNp = Math.max(...pairs.map((p) => p.np));
  const maxNr = Math.max(...pairs.map((p) => p.nr));
  const domX = lg(maxNp), domY = lg(maxNr);
  const x = (v: number) => P + (lg(v) / domX) * (W - 2 * P);
  const y = (v: number) => H - P - (lg(v) / domY) * (H - 2 * P);
  const ticks = [1, 10, 100, 1000];

  return (
    <div className="mt-6 overflow-x-auto border border-border bg-card p-4">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ minWidth: 560 }}>
        {/* grid + ticks */}
        {ticks.map((t) =>
          t <= maxNp ? (
            <g key={`x${t}`}>
              <line x1={x(t)} y1={P} x2={x(t)} y2={H - P} stroke="var(--border)" strokeWidth={1} />
              <text x={x(t)} y={H - P + 16} textAnchor="middle" className="fill-muted-foreground font-mono" fontSize={9}>
                {t}
              </text>
            </g>
          ) : null,
        )}
        {ticks.map((t) =>
          t <= maxNr ? (
            <g key={`y${t}`}>
              <line x1={P} y1={y(t)} x2={W - P} y2={y(t)} stroke="var(--border)" strokeWidth={1} />
              <text x={P - 8} y={y(t) + 3} textAnchor="end" className="fill-muted-foreground font-mono" fontSize={9}>
                {t}
              </text>
            </g>
          ) : null,
        )}
        {/* axis labels */}
        <text x={W / 2} y={H - 6} textAnchor="middle" className="fill-muted-foreground font-mono" fontSize={10}>
          production-set genes →
        </text>
        <text x={14} y={H / 2} textAnchor="middle" transform={`rotate(-90 14 ${H / 2})`} className="fill-muted-foreground font-mono" fontSize={10}>
          response-set genes →
        </text>
        {/* points */}
        {pairs.map((p, i) => (
          <circle
            key={p.term}
            cx={x(p.np)}
            cy={y(p.nr)}
            r={hover === i ? 5 : 3}
            fill="var(--accent-axle)"
            fillOpacity={hover === i ? 1 : 0.45}
            stroke={hover === i ? "var(--accent-axle)" : "none"}
            strokeWidth={1}
            onMouseEnter={() => setHover(i)}
            onMouseLeave={() => setHover(null)}
            style={{ cursor: "pointer" }}
          />
        ))}
        {/* hover label */}
        {hover !== null && (
          <text
            x={Math.min(x(pairs[hover].np) + 8, W - 120)}
            y={y(pairs[hover].nr) - 8}
            className="fill-foreground font-mono"
            fontSize={11}
          >
            {prettyTerm(pairs[hover].term)} ({pairs[hover].np}→{pairs[hover].nr})
          </text>
        )}
      </svg>
      <p className="mt-2 px-1 font-mono text-[10px] text-muted-foreground">
        {pairs.length} interactions · both axes log-scaled · hover a point
      </p>
    </div>
  );
}
