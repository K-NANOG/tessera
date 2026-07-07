import Link from "next/link";

const ANCHORS = [
  { id: "mechanism", label: "Mechanism" },
  { id: "pipeline", label: "Pipeline" },
  { id: "results", label: "Results" },
  { id: "review", label: "Review" },
];

export function TopNav() {
  return (
    <header className="sticky top-0 z-50 border-b border-border bg-background/80 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-6 md:px-12">
        <Link href="#top" className="flex items-baseline gap-2">
          <span className="text-sm font-bold uppercase tracking-tight">tessera</span>
          <span className="hidden font-mono text-[10px] uppercase tracking-[0.22em] text-[var(--accent-axle)] sm:inline">
            /calibrated
          </span>
        </Link>
        <nav className="flex items-center gap-6">
          {ANCHORS.map((a) => (
            <a
              key={a.id}
              href={`#${a.id}`}
              className="hidden font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground transition-colors hover:text-foreground sm:inline"
            >
              {a.label}
            </a>
          ))}
          <a
            href="https://github.com/sunericd/CausalInteractionBench"
            target="_blank"
            rel="noreferrer"
            className="font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground transition-colors hover:text-foreground"
          >
            Bench ↗
          </a>
        </nav>
      </div>
    </header>
  );
}
