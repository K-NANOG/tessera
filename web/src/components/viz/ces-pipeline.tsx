"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  useJson,
  type ResponseData,
  type LeaderRow,
  type ClusterRow,
  prettyTerm,
  pct,
} from "@/lib/viz";
import { cn } from "@/lib/utils";

// A driven walkthrough of the whole CES pipeline on one real interaction:
//   A. the perturbation sweep climbs 1x -> 10x, the forward/reverse response curves draw live
//   B. CES = rho_forward - rho_reverse lands as the real computed number
//   C. the naive (cell-as-unit) interval collapses to the spatially-valid (cluster-robust) one
// One timeline t in [0,1] drives all three. Play / pause / restart / scrub / pick interaction.

const DURATION = 6000; // ms for a full play-through
const A_END = 0.5; // curves drawn by here
const B_END = 0.66; // CES number settled by here

export function CesPipeline() {
  const resp = useJson<ResponseData>("/data/response_curves.json");
  const board = useJson<LeaderRow[]>("/data/leaderboard.json");
  const clusters = useJson<ClusterRow[]>("/data/clustered.json");

  const featured = useMemo(() => {
    if (!resp) return [];
    const want = [
      "granulocyte_macrophage_colony_stimulating_factor",
      "interleukin_1",
      "transforming_growth_factor_beta",
      "nerve_growth_factor",
      "histamine",
    ];
    const have = resp.curves.map((c) => c.term);
    return want.filter((t) => have.includes(t));
  }, [resp]);

  const [term, setTerm] = useState<string>("");
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const raf = useRef<number | null>(null);
  const last = useRef<number | null>(null);
  const reduced = useRef(false);

  useEffect(() => {
    reduced.current =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  }, []);

  // default term + auto-start once data is in
  useEffect(() => {
    if (featured.length && !term) {
      setTerm(featured[0]);
      if (reduced.current) setT(1);
      else setPlaying(true);
    }
  }, [featured, term]);

  // animation loop
  useEffect(() => {
    if (!playing) {
      if (raf.current) cancelAnimationFrame(raf.current);
      last.current = null;
      return;
    }
    const tick = (now: number) => {
      if (last.current == null) last.current = now;
      const dt = now - last.current;
      last.current = now;
      setT((prev) => Math.min(1, prev + dt / DURATION));
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => {
      if (raf.current) cancelAnimationFrame(raf.current);
    };
  }, [playing]);

  // stop at the end
  useEffect(() => {
    if (t >= 1 && playing) setPlaying(false);
  }, [t, playing]);

  function restart() {
    setT(0);
    setPlaying(true);
    last.current = null;
  }
  function toggle() {
    if (t >= 1) restart();
    else setPlaying((p) => !p);
  }
  function pick(nt: string) {
    setTerm(nt);
    setT(0);
    setPlaying(!reduced.current);
    last.current = null;
  }

  if (!resp || !board || !clusters || !term) {
    return (
      <div className="flex h-[28rem] items-center justify-center border border-border bg-card font-mono text-xs text-muted-foreground">
        loading pipeline…
      </div>
    );
  }

  const curve = resp.curves.find((c) => c.term === term)!;
  const real = board.find((r) => r.term === term);
  const clust = clusters.find((c) => c.term === term);
  const levels = resp.levels;

  // ---- geometry for the curve panel ----
  const W = 640, H = 300, P = 42;
  const all = [...curve.fwd, ...curve.rev].filter((v): v is number => v !== null);
  const yMin = Math.min(1, ...all) * 0.98;
  const yMax = Math.max(1, ...all) * 1.02;
  const px = (i: number) => P + (i / (levels.length - 1)) * (W - 2 * P);
  const py = (v: number) => H - P - ((v - yMin) / (yMax - yMin || 1)) * (H - 2 * P);

  // phase A reveal: fraction of the curve drawn
  const drawFrac = Math.min(1, t / A_END);
  const revealF = drawFrac * (levels.length - 1); // continuous index
  const sweepIdx = Math.min(levels.length - 1, Math.floor(revealF + 0.0001));
  const partial = (ys: (number | null)[]) => {
    const pts: string[] = [];
    for (let i = 0; i < levels.length; i++) {
      if (i > revealF) break;
      const v = ys[i];
      if (v == null) continue;
      pts.push(`${pts.length === 0 ? "M" : "L"}${px(i).toFixed(1)},${py(v).toFixed(1)}`);
    }
    return pts.join(" ");
  };

  const cesShown = t > A_END;
  const cesProg = Math.max(0, Math.min(1, (t - A_END) / (B_END - A_END)));
  const phaseC = Math.max(0, Math.min(1, (t - B_END) / (1 - B_END)));

  // ---- interval panel geometry ----
  const ILO = -0.25, IHI = 0.6;
  const izero = pct(0, ILO, IHI);
  const survives = clust && clust.cq != null && clust.cq < 0.05;

  const phaseLabel =
    t < A_END
      ? `1 · sweep the sender ${levels[sweepIdx]}×  ·  read the receiver`
      : t < B_END
        ? "2 · CES = ρ_forward − ρ_reverse"
        : "3 · honest inference · naive ⟶ cluster-robust";

  return (
    <div className="border border-border bg-card">
      {/* term picker */}
      <div className="flex flex-wrap items-center gap-1 border-b border-border px-4 py-3">
        <span className="mr-2 font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
          interaction
        </span>
        {featured.map((ft) => (
          <button
            key={ft}
            onClick={() => pick(ft)}
            className={cn(
              "px-2.5 py-1 font-mono text-[10px] uppercase tracking-[0.1em] transition-colors",
              ft === term ? "bg-foreground text-background" : "text-muted-foreground hover:text-foreground",
            )}
          >
            {prettyTerm(ft)}
          </button>
        ))}
      </div>

      {/* stage label */}
      <div className="flex items-center justify-between border-b border-border bg-secondary/30 px-4 py-2">
        <span className="font-mono text-[11px] tracking-[0.04em] text-[var(--accent-axle)]">{phaseLabel}</span>
        <span className="font-mono text-[10px] text-muted-foreground">{prettyTerm(term)}</span>
      </div>

      <div className="grid grid-cols-1 gap-0 lg:grid-cols-[1.5fr_1fr]">
        {/* curve panel */}
        <div className="border-b border-border p-4 lg:border-b-0 lg:border-r">
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
            <line x1={P} y1={py(1)} x2={W - P} y2={py(1)} stroke="var(--border)" strokeDasharray="3 3" strokeWidth={1} />
            <text x={W - P} y={py(1) - 4} textAnchor="end" className="fill-muted-foreground font-mono" fontSize={9}>
              baseline 1.0
            </text>
            <line x1={P} y1={H - P} x2={W - P} y2={H - P} stroke="var(--border)" strokeWidth={1} />
            {levels.map((lv, i) =>
              i % 2 === 0 ? (
                <text key={i} x={px(i)} y={H - P + 15} textAnchor="middle" className="fill-muted-foreground font-mono" fontSize={9}>
                  {lv}×
                </text>
              ) : null,
            )}
            <text x={W / 2} y={H - 4} textAnchor="middle" className="fill-muted-foreground font-mono" fontSize={10}>
              perturbation multiplier →
            </text>
            {/* sweep line during phase A */}
            {t < A_END && (
              <line
                x1={px(revealF)}
                y1={P - 6}
                x2={px(revealF)}
                y2={H - P}
                stroke="var(--accent-axle)"
                strokeWidth={1}
                strokeOpacity={0.5}
              />
            )}
            {/* curves (progressively revealed) */}
            <path d={partial(curve.rev)} fill="none" stroke="var(--muted-foreground)" strokeWidth={1.5} strokeOpacity={0.7} />
            <path d={partial(curve.fwd)} fill="none" stroke="var(--accent-axle)" strokeWidth={2} />
            {/* leading dots */}
            {curve.fwd[sweepIdx] != null && (
              <circle cx={px(Math.min(revealF, sweepIdx))} cy={py(curve.fwd[sweepIdx]!)} r={3.5} fill="var(--accent-axle)" />
            )}
            {curve.rev[sweepIdx] != null && (
              <circle cx={px(Math.min(revealF, sweepIdx))} cy={py(curve.rev[sweepIdx]!)} r={3} fill="var(--muted-foreground)" />
            )}
          </svg>
          <div className="mt-1 flex items-center gap-4 font-mono text-[10px] text-muted-foreground">
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-[2px] w-4 bg-[var(--accent-axle)]" /> forward (push sender → receiver)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-[2px] w-4 bg-muted-foreground/70" /> reverse (stays flat)
            </span>
          </div>
        </div>

        {/* result panel: CES lands, then the interval collapses */}
        <div className="flex flex-col justify-center gap-5 p-5">
          <div style={{ opacity: cesShown ? 1 : 0.25, transition: "opacity 300ms" }}>
            <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
              CES (real, computed)
            </div>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="text-5xl font-bold tabular-nums tracking-tight text-[var(--accent-axle)]">
                {real?.ces != null ? `${real.ces >= 0 ? "+" : ""}${(real.ces * cesProg).toFixed(2)}` : "—"}
              </span>
            </div>
            <div className="mt-2 font-mono text-[11px] tabular-nums text-muted-foreground">
              ρ_fwd {real?.rf?.toFixed(2) ?? "—"} − ρ_rev {real?.rr?.toFixed(2) ?? "—"}
            </div>
          </div>

          {/* phase C: naive vs cluster interval */}
          <div className="border-t border-border pt-4" style={{ opacity: phaseC > 0 ? 1 : 0.2, transition: "opacity 300ms" }}>
            <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
              under spatial inference
            </div>
            {clust && clust.cces != null ? (
              <div className="mt-3">
                <div className="relative h-8">
                  <div className="absolute top-0 bottom-0 w-px bg-border" style={{ left: `${izero}%` }} />
                  {/* naive — thin, present from the start of C */}
                  <div
                    className="absolute top-1 h-[2px] bg-muted-foreground/70"
                    style={{ left: `${pct(clust.lo ?? 0, ILO, IHI)}%`, width: `${Math.max(0.5, pct(clust.hi ?? 0, ILO, IHI) - pct(clust.lo ?? 0, ILO, IHI))}%` }}
                  />
                  <span className="absolute top-[-9px] font-mono text-[9px] text-muted-foreground" style={{ left: `${pct(clust.lo ?? 0, ILO, IHI)}%` }}>
                    naive
                  </span>
                  {/* cluster — widens in as phaseC advances */}
                  {(() => {
                    const clo = pct(clust.clo ?? 0, ILO, IHI);
                    const chi = pct(clust.chi ?? 0, ILO, IHI);
                    const cmid = pct(clust.cces ?? 0, ILO, IHI);
                    const w = (chi - clo) * phaseC;
                    const l = cmid - (cmid - clo) * phaseC;
                    return (
                      <>
                        <div
                          className={cn("absolute bottom-2 h-[3px]", survives ? "bg-[var(--accent-axle)]" : "bg-muted-foreground/50")}
                          style={{ left: `${l}%`, width: `${Math.max(0.5, w)}%` }}
                        />
                        <div
                          className={cn("absolute bottom-[3px] size-2 -translate-x-1/2 rotate-45", survives ? "bg-[var(--accent-axle)]" : "bg-muted-foreground/60")}
                          style={{ left: `${cmid}%` }}
                        />
                      </>
                    );
                  })()}
                </div>
                <div className="mt-2 font-mono text-[10px] text-muted-foreground">
                  {phaseC > 0.6 && (
                    <span>
                      cluster CI [{clust.clo?.toFixed(2)}, {clust.chi?.toFixed(2)}] ·{" "}
                      <span className={survives ? "text-[var(--accent-axle)]" : ""}>
                        {survives ? "survives (q<0.05)" : "collapses to zero"}
                      </span>
                    </span>
                  )}
                </div>
              </div>
            ) : (
              <p className="mt-3 font-mono text-[11px] text-muted-foreground">
                not measurable on the aging-coronal panel
              </p>
            )}
          </div>
        </div>
      </div>

      {/* transport */}
      <div className="flex items-center gap-3 border-t border-border px-4 py-3">
        <button
          onClick={toggle}
          className="flex size-7 items-center justify-center bg-foreground text-background transition-opacity hover:opacity-80"
          aria-label={playing ? "pause" : "play"}
        >
          {playing ? "❚❚" : t >= 1 ? "↻" : "▶"}
        </button>
        <button
          onClick={restart}
          className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground transition-colors hover:text-foreground"
        >
          restart
        </button>
        <input
          type="range"
          min={0}
          max={1}
          step={0.001}
          value={t}
          onChange={(e) => {
            setPlaying(false);
            setT(parseFloat(e.target.value));
          }}
          className="h-1 flex-1 cursor-pointer accent-[var(--accent-axle)]"
          aria-label="scrub timeline"
        />
        <span className="w-10 text-right font-mono text-[10px] tabular-nums text-muted-foreground">
          {Math.round(t * 100)}%
        </span>
      </div>
    </div>
  );
}
