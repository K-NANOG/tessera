import { CAVEATS, COLLAPSED, REAL, SURVIVORS, type Survivor } from "@/lib/data";
import { Section, Kicker, Stat } from "@/components/primitives";
import { Badge } from "@/components/ui/badge";

const DMIN = -0.15;
const DMAX = 0.6;
const toPct = (x: number) => ((Math.max(DMIN, Math.min(DMAX, x)) - DMIN) / (DMAX - DMIN)) * 100;

function CIRow({ s, delay }: { s: Survivor; delay: number }) {
  const lo = toPct(s.lo);
  const hi = toPct(s.hi);
  const mid = toPct(s.ces);
  return (
    <div className="grid grid-cols-[7rem_1fr_3rem] items-center gap-3 py-2">
      <span className="truncate font-mono text-xs">{s.term}</span>
      <div className="relative h-5">
        {/* zero line */}
        <div
          className="absolute top-0 bottom-0 w-px bg-border"
          style={{ left: `${toPct(0)}%` }}
        />
        {/* CI whisker */}
        <div
          className="cb-grow-x absolute top-1/2 h-px -translate-y-1/2 bg-muted-foreground/60"
          style={{ left: `${lo}%`, width: `${hi - lo}%`, animationDelay: `${delay}ms` }}
        />
        {/* point estimate */}
        <div
          className="absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rotate-45 bg-[var(--accent-axle)]"
          style={{ left: `${mid}%` }}
        />
      </div>
      <span className="text-right font-mono text-xs tabular-nums">+{s.ces.toFixed(2)}</span>
    </div>
  );
}

export function Results() {
  return (
    <Section
      id="results"
      index="09"
      title="The count that survives"
      lead="The region is the spatial unit, and there are four of them. The naive test calls 28 of the 53 measurable interactions significant. Under spatially-valid inference, 11 remain, a 2.5× deflation that names a trustworthy core instead of inflating one."
    >
      <div className="grid grid-cols-2 gap-8 sm:grid-cols-4">
        <Stat value={String(REAL.measurable)} label="measurable interactions" />
        <Stat value={String(REAL.naiveSig)} label="naive-significant" />
        <Stat value={String(REAL.clusterSig)} label="cluster-robust survive" tone="axle" />
        <Stat value={`${REAL.inflation}×`} label="significance inflation" tone="axle" />
      </div>

      <div className="mt-16 grid grid-cols-1 gap-10 lg:grid-cols-[1.2fr_0.8fr]">
        {/* survivors */}
        <div className="border border-border bg-card p-6 md:p-8">
          <div className="flex items-center justify-between">
            <Kicker>the surviving core · region 95% CI clear of 0</Kicker>
            <Badge variant="axle">11 / 53</Badge>
          </div>
          <div className="mt-6 flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
            <span>−0.15</span>
            <span>CES (region-clustered)</span>
            <span>+0.60</span>
          </div>
          <div className="mt-1 divide-y divide-border/60">
            {SURVIVORS.map((s, i) => (
              <CIRow key={s.term} s={s} delay={i * 60} />
            ))}
          </div>
          <p className="mt-6 border-t border-border pt-5 text-xs leading-relaxed text-muted-foreground">
            These are the immune and growth-factor core, reported as what the spatial information
            actually supports. Read them as a floor rather than a verdict that the rest are null.
          </p>
        </div>

        {/* collapsed + reproduction */}
        <div className="flex flex-col gap-8">
          <div className="border border-border bg-secondary/30 p-6">
            <Kicker>collapse under proper inference</Kicker>
            <p className="mt-3 text-xs leading-relaxed text-muted-foreground">
              Naive-significant, but the region CI crosses zero:
            </p>
            <div className="mt-4 flex flex-col gap-2 font-mono text-xs tabular-nums">
              {COLLAPSED.map((c) => (
                <div key={c.term} className="flex items-center justify-between">
                  <span>{c.term}</span>
                  <span className="text-muted-foreground">
                    [{c.lo.toFixed(2)}, {c.hi > 0 ? "+" : ""}
                    {c.hi.toFixed(2)}]
                  </span>
                </div>
              ))}
            </div>
            <p className="mt-4 text-[11px] leading-relaxed text-muted-foreground">
              histamine&rsquo;s interval is honestly enormous; with four regions the test refuses to
              pretend it knows more than it does.
            </p>
          </div>

          <div className="border border-border bg-card p-6">
            <Kicker>honest reproduction</Kicker>
            <div className="mt-4 flex items-end gap-4">
              <div>
                <div className="text-4xl font-bold tabular-nums tracking-tight">
                  {REAL.meanCes.toFixed(3)}
                </div>
                <div className="mt-1 font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
                  reproduced (pos-fwd mean)
                </div>
              </div>
              <div className="pb-1 font-mono text-sm text-muted-foreground">
                vs {REAL.publishedCes.toFixed(3)} published
              </div>
            </div>
            <p className="mt-4 text-xs leading-relaxed text-muted-foreground">
              On the {REAL.measurable} interactions the panel can measure, {REAL.posForward} (
              {Math.round((REAL.posForward / REAL.measurable) * 100)}%) show the causal direction. The
              gap to 0.094 is a named open question; the distribution is right, the mean dragged by the
              metabolite tail.
            </p>
          </div>
        </div>
      </div>

      {/* caveats */}
      <div className="mt-16">
        <Kicker>the discipline, turned on our own result</Kicker>
        <div className="mt-4 grid grid-cols-1 gap-px border border-border bg-border md:grid-cols-2">
          {CAVEATS.map((c, i) => (
            <div key={i} className="bg-card p-5">
              <span className="font-mono text-[11px] text-[var(--accent-axle)]">
                0{i + 1}
              </span>
              <p className="mt-2 text-xs leading-relaxed text-muted-foreground">{c}</p>
            </div>
          ))}
        </div>
      </div>
    </Section>
  );
}
