import { META } from "@/lib/data";
import { Kicker } from "@/components/primitives";

export function SiteFooter() {
  return (
    <footer className="border-t border-border">
      <div className="mx-auto max-w-6xl px-6 py-16 md:px-12">
        <div className="grid grid-cols-1 gap-10 md:grid-cols-[1.4fr_1fr_1fr]">
          <div>
            <span className="text-sm font-bold uppercase tracking-tight">tessera</span>
            <p className="mt-3 max-w-sm text-xs leading-relaxed text-muted-foreground">
              {META.tagline} The Causality Enrichment Score standing on its own, with the interval, the
              null, and the replicate the release left out.
            </p>
          </div>
          <div>
            <Kicker>build</Kicker>
            <ul className="mt-3 space-y-1.5 font-mono text-xs text-muted-foreground">
              <li>{META.tests} tests passing</li>
              <li>{META.deps} numerical deps</li>
              <li>{META.interactions} GO-curated interactions</li>
              <li>scores without a GPU</li>
            </ul>
          </div>
          <div>
            <Kicker>method</Kicker>
            <ul className="mt-3 space-y-1.5 font-mono text-xs text-muted-foreground">
              <li>Zou 2007 · overlapping-corr CI</li>
              <li>Squair 2021 · pseudoreplication</li>
              <li>NEBULA · mixed-model class</li>
              <li>CAMERA / Langsrud · null</li>
            </ul>
          </div>
        </div>
        <div className="mt-12 flex flex-col gap-2 border-t border-border pt-6 font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground sm:flex-row sm:items-center sm:justify-between">
          <span>tessera · calibrated grading for spatial causality</span>
          <span>numbers verified against the test suite, not illustrative</span>
        </div>
      </div>
    </footer>
  );
}
