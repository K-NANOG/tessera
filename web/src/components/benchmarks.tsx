import { GSWEEP, HEAD_TO_HEAD, NOMINAL_ALPHA } from "@/lib/data";
import { Section, Kicker, BarMeter, Stat } from "@/components/primitives";
import { cn } from "@/lib/utils";

const NULL_BARS = HEAD_TO_HEAD.filter((r) => r.metric === "FPR" && r.layout === "balanced")[0];

export function Benchmarks() {
  return (
    <Section
      id="calibration"
      index="07"
      title="Is the significance honest?"
      lead="The simulation isolates one mechanism, spatially-correlated cells under a true null, where the right answer is known to be nothing. A calibrated test fires about 5% of the time. The naive test fires nine times as often. All three estimators run through the real shipped functions under one decision rule."
    >
      {/* the headline: FPR under the null */}
      <div className="grid grid-cols-1 gap-10 lg:grid-cols-[1.1fr_0.9fr]">
        <div className="border border-border bg-card p-6 md:p-8">
          <div className="flex items-baseline justify-between">
            <Kicker>false-positive rate · null · G=4</Kicker>
            <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-[var(--accent-axle)]">
              ↑ vertical rule = α 0.05
            </span>
          </div>
          <div className="mt-8 flex flex-col gap-7">
            <BarMeter
              label="naive (cell-as-unit)"
              value={NULL_BARS.naive}
              tone="axle"
              mark={NOMINAL_ALPHA}
              delay={0}
            />
            <BarMeter
              label="pseudobulk"
              value={NULL_BARS.pseudobulk}
              tone="fg"
              mark={NOMINAL_ALPHA}
              delay={120}
            />
            <BarMeter
              label="mixed-effects"
              value={NULL_BARS.mixed}
              tone="fg"
              mark={NOMINAL_ALPHA}
              delay={240}
            />
          </div>
          <p className="mt-8 border-t border-border pt-5 text-xs leading-relaxed text-muted-foreground">
            Close to half of every &ldquo;significant&rdquo; call under the null is an artifact of
            treating correlated cells as independent. Both replicate-aware estimators pull it back to
            nominal.
          </p>
        </div>

        <div className="flex flex-col justify-center gap-10">
          <Stat value="~9×" label="status-quo false-positive inflation" tone="axle" sub="naive 0.475 vs nominal 0.05" />
          <Stat value="2" label="independent fixes that agree" sub="pseudobulk t · NEBULA-class mixed model" />
        </div>
      </div>

      {/* full table */}
      <div className="mt-16">
        <Kicker>head-to-head · G=4 · 400 reps</Kicker>
        <div className="mt-4 overflow-x-auto border border-border">
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr className="border-b border-border bg-secondary/40 text-left font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
                <th className="px-4 py-3 font-medium">regime</th>
                <th className="px-4 py-3 font-medium">layout</th>
                <th className="px-4 py-3 text-right font-medium">naive</th>
                <th className="px-4 py-3 text-right font-medium">pseudobulk</th>
                <th className="px-4 py-3 text-right font-medium">mixed</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {HEAD_TO_HEAD.map((r, i) => (
                <tr key={i} className="border-b border-border last:border-0">
                  <td className="px-4 py-3">
                    <span className="font-sans">{r.regime}</span>
                    <span className="ml-2 text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
                      {r.metric}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-muted-foreground">{r.layout}</td>
                  <td
                    className={cn(
                      "px-4 py-3 text-right",
                      r.metric === "FPR" && "text-[var(--accent-axle)]",
                    )}
                  >
                    {r.naive.toFixed(3)}
                  </td>
                  <td className="px-4 py-3 text-right">{r.pseudobulk.toFixed(3)}</td>
                  <td className="px-4 py-3 text-right">{r.mixed.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-muted-foreground">
          Under signal, the naive column&rsquo;s high &ldquo;power&rdquo; is empty; a test that rejects
          45% of true nulls rejects almost anything. Between the two calibrated methods, neither
          dominates.
        </p>
      </div>

      {/* G-sweep */}
      <div className="mt-16">
        <Kicker>power vs replicates · balanced · 40 cells/cluster</Kicker>
        <h3 className="mt-3 max-w-2xl text-xl font-bold uppercase tracking-tight">
          The two fixes converge, and stay calibrated as G grows
        </h3>
        <div className="mt-6 grid grid-cols-2 gap-px border border-border bg-border sm:grid-cols-4">
          {GSWEEP.map((g) => (
            <div key={g.g} className="bg-card p-5">
              <div className="font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
                G = {g.g}
              </div>
              <div className="mt-3 text-3xl font-bold tabular-nums tracking-tight">
                {g.mixedPow.toFixed(2)}
              </div>
              <div className="mt-1 font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
                mixed power
              </div>
              <div className="mt-3 border-t border-border pt-3 font-mono text-[11px] tabular-nums text-muted-foreground">
                pb {g.pseudobulkPow.toFixed(2)} · fpr {g.mixedFpr.toFixed(2)}
              </div>
            </div>
          ))}
        </div>
        <p className="mt-3 text-xs text-muted-foreground">
          Mixed tracks pseudobulk at every G. The honest reading reports the simpler pseudobulk as
          primary and the NEBULA-class mixed model as the agreeing check, no claim that one beats the
          other.
        </p>
      </div>
    </Section>
  );
}
