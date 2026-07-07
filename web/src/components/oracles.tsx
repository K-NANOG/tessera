import { ORACLES, INVARIANTS, META } from "@/lib/data";
import { Section, Kicker } from "@/components/primitives";

export function Oracles() {
  return (
    <Section
      id="oracles"
      index="03"
      title="The grader grades itself first"
      lead="Before any real tissue, the harness scores generators whose answer is fixed by construction. A pure causal signal must come out positive; its mirror, negative; a generator that ignores the perturbation, exactly zero. A blind model that still scored above zero would prove the metric rewards noise. The suite checks this on every commit."
    >
      <div className="grid grid-cols-1 gap-px border border-border bg-border sm:grid-cols-2 lg:grid-cols-4">
        {ORACLES.map((o) => (
          <div key={o.name} className="flex flex-col bg-card p-6">
            <div className="flex items-center justify-between">
              <span className="text-base font-bold lowercase tracking-tight">{o.name}</span>
              <span className="font-mono text-[10px] uppercase tracking-[0.16em] text-[var(--accent-axle)]">
                pass
              </span>
            </div>
            <p className="mt-4 flex-1 text-xs leading-relaxed text-muted-foreground">{o.build}</p>
            <div className="mt-5 border-t border-border pt-4">
              <div className="font-mono text-lg tabular-nums tracking-tight">{o.must}</div>
              <div className="mt-1 font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
                {o.detail}
              </div>
            </div>
          </div>
        ))}
      </div>

      <div className="mt-12">
        <Kicker>metamorphic invariants · properties, not point values</Kicker>
        <div className="mt-4 grid grid-cols-1 gap-px border border-border bg-border md:grid-cols-3">
          {INVARIANTS.map((inv, i) => (
            <div key={i} className="bg-card p-6">
              <div className="font-mono text-[11px] text-[var(--accent-axle)]">{`I${i + 1}`}</div>
              <p className="mt-3 text-xs leading-relaxed text-muted-foreground">{inv}</p>
            </div>
          ))}
        </div>
        <p className="mt-6 max-w-2xl text-xs leading-relaxed text-muted-foreground">
          A neutral baseline that ignores the input scores exactly zero, so a positive number can only
          come from the model reading the perturbation. {META.tests} tests hold these before the
          harness is allowed near the aging-coronal data, several of them property-based, drawing the
          edge cases rather than hand-picking them.
        </p>
      </div>
    </Section>
  );
}
