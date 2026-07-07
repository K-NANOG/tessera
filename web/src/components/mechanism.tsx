import { CES_STEPS, THREE_METHODS } from "@/lib/data";
import { Section, Kicker } from "@/components/primitives";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

function VerdictBadge({ verdict }: { verdict: string }) {
  if (verdict === "broken") return <Badge variant="outline">~9× inflated</Badge>;
  return <Badge variant="axle">calibrated</Badge>;
}

export function Mechanism() {
  return (
    <Section
      id="mechanism"
      index="02"
      title="How a cause becomes a number"
      lead="A sender releases a signal; a neighbor with the receptor shifts its genes. The arrow runs one way, producer to responder. CES reads that asymmetry, since a model can reproduce the pattern from bare co-occurrence and never learn which cell moved first."
    >
      {/* CES formula */}
      <div className="mb-12 border border-border bg-card p-6 md:p-8">
        <Kicker>causality enrichment score</Kicker>
        <div className="mt-4 font-mono text-2xl tracking-tight md:text-3xl">
          CES <span className="text-muted-foreground">=</span> ρ
          <sub className="text-[var(--accent-axle)]">forward</sub>{" "}
          <span className="text-muted-foreground">−</span> ρ
          <sub className="text-muted-foreground">reverse</sub>
        </div>
        <p className="mt-4 max-w-2xl text-sm leading-relaxed text-muted-foreground">
          CES is a difference of two Spearman correlations that share the same perturbation grid. That
          shared variable makes them dependent and overlapping, which is why the textbook interval is
          the wrong width and a random-gene null is invalid. tessera attaches the correct ones.
        </p>
      </div>

      {/* four steps */}
      <div className="grid grid-cols-1 gap-px border border-border bg-border sm:grid-cols-2 lg:grid-cols-4">
        {CES_STEPS.map((s) => (
          <div key={s.k} className="bg-card p-6">
            <div className="font-mono text-[11px] text-[var(--accent-axle)]">{s.k}</div>
            <h3 className="mt-3 text-sm font-semibold uppercase tracking-tight">{s.title}</h3>
            <p className="mt-2 text-xs leading-relaxed text-muted-foreground">{s.body}</p>
          </div>
        ))}
      </div>

      {/* the pseudoreplication trap + three estimators */}
      <div className="mt-16">
        <Kicker>the trap · and the three ways to score it</Kicker>
        <h3 className="mt-3 max-w-2xl text-xl font-bold uppercase tracking-tight">
          Cells in a tissue are not independent
        </h3>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-muted-foreground">
          Cells packed side by side bathe in the same local chemistry, so their responses move
          together. The public pipeline pools every one of them into a single correlation and counts
          each as an independent vote, the pseudoreplication error (Squair 2021). The replicate is the
          animal. tessera scores three ways so the inflation shows and the fix is read twice.
        </p>

        <div className="mt-8 grid grid-cols-1 gap-px border border-border bg-border md:grid-cols-3">
          {THREE_METHODS.map((m) => (
            <div
              key={m.key}
              className={cn(
                "flex flex-col bg-card p-6",
                m.verdict === "broken" && "bg-secondary/40",
              )}
            >
              <div className="flex items-center justify-between">
                <span className="text-base font-bold lowercase tracking-tight">{m.name}</span>
                <VerdictBadge verdict={m.verdict} />
              </div>
              <div className="mt-1 font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
                {m.sub}
              </div>
              <p className="mt-4 text-xs leading-relaxed text-muted-foreground">{m.desc}</p>
            </div>
          ))}
        </div>
      </div>
    </Section>
  );
}
