import { META } from "@/lib/data";
import { Kicker } from "@/components/primitives";
import { Button } from "@/components/ui/button";

const THESIS = [
  {
    k: "the gap",
    v: "data only",
    d: "CausalInteractionBench shipped 133 gene-set pairs and no scoring code.",
  },
  {
    k: "the fix",
    v: "CES, clean",
    d: "The Causality Enrichment Score stands on its own, for any model.",
  },
  {
    k: "the edge",
    v: "calibration",
    d: "It adds the replicate-valid inference the release left out.",
  },
];

export function Hero() {
  return (
    <section id="top" className="relative">
      <div className="mx-auto max-w-6xl px-6 pb-20 pt-20 md:px-12 md:pb-28 md:pt-28">
        <div className="cb-fade-up">
          <Kicker>tessera · calibrated grading for directional cell–cell causality</Kicker>
          <h1 className="mt-6 max-w-4xl text-5xl font-bold uppercase leading-[0.95] tracking-tight md:text-7xl">
            The grade existed.
            <br />
            The grading machine{" "}
            <span className="text-[var(--accent-axle)]">did not.</span>
          </h1>
          <p className="mt-8 max-w-2xl text-base leading-relaxed text-muted-foreground">
            {META.blurb}
          </p>

          <div className="mt-8">
            <Button asChild variant="axle" size="lg">
              <a href="#tissue">Start with the tissue ↓</a>
            </Button>
          </div>

          <p className="mt-8 font-mono text-[11px] uppercase tracking-[0.16em] text-muted-foreground">
            model-agnostic · pure python, {META.deps} deps · scores without a GPU · {META.tests} tests
          </p>
        </div>
      </div>

      {/* the one-line thesis strip */}
      <div className="border-y border-border bg-secondary/40">
        <div className="mx-auto grid max-w-6xl grid-cols-1 divide-y divide-border md:grid-cols-3 md:divide-x md:divide-y-0">
          {THESIS.map((c) => (
            <div key={c.k} className="px-6 py-8 md:px-10">
              <Kicker>{c.k}</Kicker>
              <div className="mt-2 text-2xl font-bold uppercase tracking-tight">{c.v}</div>
              <p className="mt-2 text-xs leading-relaxed text-muted-foreground">{c.d}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
