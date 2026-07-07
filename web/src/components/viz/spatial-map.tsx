"use client";

import { useEffect, useRef, useState } from "react";
import { type Spatial, ctColor, rgColor } from "@/lib/viz";
import { cn } from "@/lib/utils";

type ColorBy = "celltype" | "region";

export function SpatialMap({ data }: { data: Spatial }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [sectionIdx, setSectionIdx] = useState(0);
  const [colorBy, setColorBy] = useState<ColorBy>("celltype");
  const [hover, setHover] = useState<{ x: number; y: number; ct: string; rg: string } | null>(null);

  const section = data.sections[sectionIdx];
  const legend = colorBy === "celltype" ? data.legend_celltype : data.legend_region;
  const colorFn = colorBy === "celltype" ? ctColor : rgColor;

  // bounds for the current section (preserve aspect ratio)
  const bounds = useRef({ minX: 0, maxX: 1, minY: 0, maxY: 1 });
  useEffect(() => {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of section.cells) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    bounds.current = { minX, maxX, minY, maxY };
  }, [section]);

  // draw
  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = wrap.clientWidth;
    const H = Math.round(W * 0.62);
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.height = `${H}px`;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);

    const { minX, maxX, minY, maxY } = bounds.current;
    const pad = 14;
    const sx = (W - 2 * pad) / (maxX - minX || 1);
    const sy = (H - 2 * pad) / (maxY - minY || 1);
    const s = Math.min(sx, sy);
    const offX = pad + (W - 2 * pad - s * (maxX - minX)) / 2;
    const offY = pad + (H - 2 * pad - s * (maxY - minY)) / 2;
    // y flipped so dorsal is up
    const px = (x: number) => offX + (x - minX) * s;
    const py = (y: number) => H - (offY + (y - minY) * s);

    const r = section.cells.length > 18000 ? 1.1 : 1.5;
    for (const [x, y, ci, ri] of section.cells) {
      ctx.fillStyle = colorFn(legend[colorBy === "celltype" ? ci : ri]);
      ctx.globalAlpha = 0.82;
      ctx.beginPath();
      ctx.arc(px(x), py(y), r, 0, 6.283);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }, [section, colorBy, legend, colorFn]);

  function onMove(e: React.MouseEvent) {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const { minX, maxX, minY, maxY } = bounds.current;
    const W = rect.width, H = rect.height, pad = 14;
    const s = Math.min((W - 2 * pad) / (maxX - minX || 1), (H - 2 * pad) / (maxY - minY || 1));
    const offX = pad + (W - 2 * pad - s * (maxX - minX)) / 2;
    const offY = pad + (H - 2 * pad - s * (maxY - minY)) / 2;
    // nearest cell within 6px (cheap linear scan; 22k pts is fine)
    let best = -1, bestD = 36;
    for (let i = 0; i < section.cells.length; i++) {
      const [x, y] = section.cells[i];
      const cx = offX + (x - minX) * s;
      const cy = H - (offY + (y - minY) * s);
      const d = (cx - mx) ** 2 + (cy - my) ** 2;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    if (best >= 0) {
      const [, , ci, ri] = section.cells[best];
      setHover({ x: mx, y: my, ct: data.legend_celltype[ci], rg: data.legend_region[ri] });
    } else {
      setHover(null);
    }
  }

  return (
    <div className="border border-border bg-card">
      {/* controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
        <div className="flex items-center gap-1">
          {data.sections.map((sec, i) => (
            <button
              key={sec.slide}
              onClick={() => setSectionIdx(i)}
              className={cn(
                "px-3 py-1.5 font-mono text-[10px] uppercase tracking-[0.14em] transition-colors",
                i === sectionIdx
                  ? "bg-foreground text-background"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              {sec.age < 12 ? "young" : "old"} · {sec.age}mo
            </button>
          ))}
        </div>
        <div className="flex items-center gap-1">
          {(["celltype", "region"] as ColorBy[]).map((c) => (
            <button
              key={c}
              onClick={() => setColorBy(c)}
              className={cn(
                "px-3 py-1.5 font-mono text-[10px] uppercase tracking-[0.14em] transition-colors",
                c === colorBy
                  ? "text-[var(--accent-axle)]"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              {c}
            </button>
          ))}
        </div>
      </div>

      {/* canvas */}
      <div ref={wrapRef} className="relative" onMouseMove={onMove} onMouseLeave={() => setHover(null)}>
        <canvas ref={canvasRef} className="block w-full" />
        {hover && (
          <div
            className="pointer-events-none absolute z-10 -translate-y-full border border-border bg-popover px-2 py-1 font-mono text-[10px] shadow-sm"
            style={{ left: Math.min(hover.x + 8, 280), top: hover.y - 6 }}
          >
            <span style={{ color: ctColor(hover.ct) }}>●</span> {hover.ct}
            <span className="text-muted-foreground"> · {hover.rg}</span>
          </div>
        )}
        <div className="pointer-events-none absolute bottom-2 right-3 font-mono text-[9px] uppercase tracking-[0.16em] text-muted-foreground">
          mouse {section.mouse} · slide {section.slide} · {section.n.toLocaleString()} cells
        </div>
      </div>

      {/* legend */}
      <div className="flex flex-wrap gap-x-4 gap-y-1.5 border-t border-border px-4 py-3">
        {legend.map((name) => (
          <span key={name} className="flex items-center gap-1.5 font-mono text-[10px] text-muted-foreground">
            <span
              className="inline-block size-2 rounded-full"
              style={{ background: colorFn(name) }}
            />
            {name}
          </span>
        ))}
      </div>
    </div>
  );
}
