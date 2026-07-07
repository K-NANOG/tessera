import { GRAVEYARD } from "@/lib/data";
import { Section, Kicker } from "@/components/primitives";
import { Badge } from "@/components/ui/badge";

export function Graveyard() {
  return (
    <Section
      id="review"
      index="10"
      title="What survived, what died"
      lead="Four candidate findings went through adversarial review, each one attacked by a panel trying to kill the claim. Three of the exciting ones fell. The one conservative result held. A tool that discards its own best-looking findings before they ship is the whole credibility argument, since the only claims left standing are the ones that could not be broken."
    >
      <div className="grid grid-cols-1 gap-px border border-border bg-border">
        {GRAVEYARD.map((v) => {
          const survived = v.status === "survived";
          return (
            <div
              key={v.claim}
              className={`grid grid-cols-1 gap-4 bg-card p-6 md:grid-cols-[1.1fr_1.4fr] md:p-8 ${
                survived ? "" : "bg-secondary/30"
              }`}
            >
              <div>
                <div className="flex items-center gap-3">
                  {survived ? (
                    <Badge variant="axle">survived</Badge>
                  ) : (
                    <Badge variant="outline">died</Badge>
                  )}
                  <span className="font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
                    {v.round}
                  </span>
                </div>
                <h3
                  className={`mt-4 text-xl font-bold uppercase tracking-tight ${
                    survived ? "text-[var(--accent-axle)]" : ""
                  }`}
                >
                  {v.claim}
                </h3>
              </div>
              <p className="self-center text-sm leading-relaxed text-muted-foreground">{v.why}</p>
            </div>
          );
        })}
      </div>

      <div className="mt-10">
        <Kicker>the discipline</Kicker>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-muted-foreground">
          Every death was the review working. One calibration-grade contribution survived every
          attack, and three exciting alternatives were caught and set down before they could mislead
          anyone. The honesty is the product.
        </p>
      </div>
    </Section>
  );
}
