"use client";

import { useMemo, useState } from "react";
import { useJson, type ResponseData, type LeaderRow, prettyTerm } from "@/lib/viz";

// fig4/fig5 as a native chart: every interaction placed in model-behaviour space.
// x = forward response at full push (10x), y = reverse response at full push.
// Below the diagonal = forward dominates = causal (positive CES); on it = symmetric.
export function BehaviourSpace() {
  const resp = useJson<ResponseData>("/data/response_curves.json");
  const board = useJson<LeaderRow[]>("/data/leaderboard.json");
  const [hover, setHover] = useState<number | null>(null);

  const pts = useMemo(() => {
    if (!resp || !board) return [];
    const ces = new Map(board.map((r) => [r.term, r.ces]));
    return resp.curves
      .map((c) => {
        const f = c.fwd[c.fwd.length - 1];
        const r = c.rev[c.rev.length - 1];
        if (f == null || r == null) return null;
        return { term: c.term, x: f, y: r, ces: ces.get(c.term) ?? null, n: c.n };
      })
      .filter((p): p is { term: string; x: number; y: number; ces: number | null; n: number } => p !== null);
  }, [resp, board]);

  if (!resp || !board) {
    return (
      <div className="flex h-80 items-center justify-center border border-border bg-card font-mono text-xs text-muted-foreground">
        loading behaviour space…
      </div>
    );
  }

  const W = 560, H = 380, P = 48;
  const vals = pts.flatMap((p) => [p.x, p.y]);
  const lo = Math.min(...vals) * 0.99;
  const hi = Math.max(...vals) * 1.01;
  const sx = (v: number) => P + ((v - lo) / (hi - lo || 1)) * (W - 2 * P);
  const sy = (v: number) => H - P - ((v - lo) / (hi - lo || 1)) * (H - 2 * P);
  const color = (ces: number | null) =>
    ces != null && ces > 0 ? "var(--accent-axle)" : "var(--muted-foreground)";

  return (
    <div className="border border-border bg-card p-4">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        {/* y = x diagonal: symmetric response (CES ~ 0) */}
        <line x1={sx(lo)} y1={sy(lo)} x2={sx(hi)} y2={sy(hi)} stroke="var(--border)" strokeDasharray="4 3" strokeWidth={1} />
        <text x={sx(hi) - 4} y={sy(hi) + 14} textAnchor="end" className="fill-muted-foreground font-mono" fontSize={9}>
          symmetric (CES≈0)
        </text>
        {/* axes */}
        <line x1={P} y1={H - P} x2={W - P} y2={H - P} stroke="var(--border)" strokeWidth={1} />
        <line x1={P} y1={P} x2={P} y2={H - P} stroke="var(--border)" strokeWidth={1} />
        <text x={W / 2} y={H - 6} textAnchor="middle" className="fill-muted-foreground font-mono" fontSize={10}>
          forward response at 10× →
        </text>
        <text x={14} y={H / 2} textAnchor="middle" transform={`rotate(-90 14 ${H / 2})`} className="fill-muted-foreground font-mono" fontSize={10}>
          reverse response at 10× →
        </text>
        {/* points */}
        {pts.map((p, i) => (
          <circle
            key={p.term}
            cx={sx(p.x)}
            cy={sy(p.y)}
            r={hover === i ? 6 : 4}
            fill={color(p.ces)}
            fillOpacity={hover === i ? 1 : 0.5}
            onMouseEnter={() => setHover(i)}
            onMouseLeave={() => setHover(null)}
            style={{ cursor: "pointer" }}
          />
        ))}
        {hover !== null && (
          <text
            x={Math.min(sx(pts[hover].x) + 8, W - 130)}
            y={sy(pts[hover].y) - 8}
            className="fill-foreground font-mono"
            fontSize={11}
          >
            {prettyTerm(pts[hover].term)} · CES {pts[hover].ces != null ? pts[hover].ces!.toFixed(2) : "-"}
          </text>
        )}
      </svg>
      <p className="mt-2 px-1 font-mono text-[10px] text-muted-foreground">
        {pts.length} interactions · below the diagonal the forward push moves the receiver more than the
        reverse moves the sender, the causal signature · blue = positive CES
      </p>
    </div>
  );
}
