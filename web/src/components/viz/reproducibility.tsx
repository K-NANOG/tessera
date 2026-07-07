"use client";

import { useMemo, useState } from "react";
import { useJson, prettyTerm } from "@/lib/viz";

type Repro = { term: string; aug: number; base: number; n: number };

function spearman(a: number[], b: number[]): number {
  const rank = (xs: number[]) => {
    const order = [...xs.keys()].sort((i, j) => xs[i] - xs[j]);
    const r = new Array(xs.length).fill(0);
    order.forEach((idx, k) => (r[idx] = k));
    return r;
  };
  const ra = rank(a), rb = rank(b), n = a.length;
  const m = (v: number[]) => v.reduce((x, y) => x + y, 0) / v.length;
  const ma = m(ra), mb = m(rb);
  let cov = 0, sa = 0, sb = 0;
  for (let i = 0; i < n; i++) {
    cov += (ra[i] - ma) * (rb[i] - mb);
    sa += (ra[i] - ma) ** 2;
    sb += (rb[i] - mb) ** 2;
  }
  return cov / Math.sqrt(sa * sb);
}

// fig2 as a native chart: per-interaction CES on the augmented test set vs the base test set.
// Points hugging the diagonal = the score is stable across the augmentation config.
export function Reproducibility() {
  const data = useJson<Repro[]>("/data/repro.json");
  const [hover, setHover] = useState<number | null>(null);

  const rho = useMemo(
    () => (data && data.length ? spearman(data.map((d) => d.aug), data.map((d) => d.base)) : 0),
    [data],
  );

  if (!data) {
    return (
      <div className="flex h-80 items-center justify-center border border-border bg-card font-mono text-xs text-muted-foreground">
        loading reproducibility…
      </div>
    );
  }

  const W = 460, H = 380, P = 50;
  const vals = data.flatMap((d) => [d.aug, d.base]);
  const lo = Math.min(...vals, 0) * 1.05;
  const hi = Math.max(...vals) * 1.05;
  const sx = (v: number) => P + ((v - lo) / (hi - lo || 1)) * (W - 2 * P);
  const sy = (v: number) => H - P - ((v - lo) / (hi - lo || 1)) * (H - 2 * P);

  return (
    <div className="border border-border bg-card p-4">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        {/* identity line */}
        <line x1={sx(lo)} y1={sy(lo)} x2={sx(hi)} y2={sy(hi)} stroke="var(--border)" strokeDasharray="4 3" strokeWidth={1} />
        {/* zero lines */}
        <line x1={sx(0)} y1={P} x2={sx(0)} y2={H - P} stroke="var(--border)" strokeWidth={1} strokeOpacity={0.5} />
        <line x1={P} y1={sy(0)} x2={W - P} y2={sy(0)} stroke="var(--border)" strokeWidth={1} strokeOpacity={0.5} />
        <line x1={P} y1={H - P} x2={W - P} y2={H - P} stroke="var(--border)" strokeWidth={1} />
        <line x1={P} y1={P} x2={P} y2={H - P} stroke="var(--border)" strokeWidth={1} />
        <text x={W / 2} y={H - 6} textAnchor="middle" className="fill-muted-foreground font-mono" fontSize={10}>
          CES · base test set →
        </text>
        <text x={14} y={H / 2} textAnchor="middle" transform={`rotate(-90 14 ${H / 2})`} className="fill-muted-foreground font-mono" fontSize={10}>
          CES · augmented test set →
        </text>
        {data.map((d, i) => (
          <circle
            key={d.term}
            cx={sx(d.base)}
            cy={sy(d.aug)}
            r={hover === i ? 6 : 4}
            fill="var(--accent-axle)"
            fillOpacity={hover === i ? 1 : 0.5}
            onMouseEnter={() => setHover(i)}
            onMouseLeave={() => setHover(null)}
            style={{ cursor: "pointer" }}
          />
        ))}
        {hover !== null && (
          <text x={Math.min(sx(data[hover].base) + 8, W - 110)} y={sy(data[hover].aug) - 8} className="fill-foreground font-mono" fontSize={11}>
            {prettyTerm(data[hover].term)}
          </text>
        )}
        {/* rank-agreement badge */}
        <text x={W - P} y={P + 4} textAnchor="end" className="fill-[var(--accent-axle)] font-mono" fontSize={13} fontWeight={700}>
          ρ = {rho >= 0 ? "+" : ""}{rho.toFixed(2)}
        </text>
        <text x={W - P} y={P + 18} textAnchor="end" className="fill-muted-foreground font-mono" fontSize={9}>
          rank agreement
        </text>
      </svg>
      <p className="mt-2 px-1 font-mono text-[10px] text-muted-foreground">
        {data.length} interactions · the same model scored on two test-set builds · the ranking the
        leaderboard depends on is stable
      </p>
    </div>
  );
}
