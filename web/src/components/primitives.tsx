import { cn } from "@/lib/utils";

export function Kicker({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <p
      className={cn(
        "font-mono text-[10px] uppercase tracking-[0.22em] text-muted-foreground",
        className,
      )}
    >
      {children}
    </p>
  );
}

export function Section({
  id,
  index,
  title,
  lead,
  children,
}: {
  id: string;
  index: string;
  title: string;
  lead?: string;
  children: React.ReactNode;
}) {
  return (
    <section id={id} className="scroll-mt-14 border-t border-border">
      <div className="mx-auto max-w-6xl px-6 py-20 md:px-12 md:py-28">
        <header className="mb-12 max-w-2xl">
          <Kicker>
            {index} / {id}
          </Kicker>
          <h2 className="mt-3 text-3xl font-bold uppercase tracking-tight md:text-4xl">{title}</h2>
          {lead && <p className="mt-4 text-sm leading-relaxed text-muted-foreground">{lead}</p>}
        </header>
        {children}
      </div>
    </section>
  );
}

// Horizontal Swiss bar meter. value in [0,1]. `mark` draws a reference tick (e.g. alpha=0.05).
export function BarMeter({
  value,
  label,
  caption,
  tone = "muted",
  mark,
  delay = 0,
}: {
  value: number;
  label: string;
  caption?: string;
  tone?: "axle" | "fg" | "muted";
  mark?: number;
  delay?: number;
}) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  const fill =
    tone === "axle"
      ? "bg-[var(--accent-axle)]"
      : tone === "fg"
        ? "bg-foreground"
        : "bg-muted-foreground/50";
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <span className="font-mono text-[11px] uppercase tracking-[0.14em] text-muted-foreground">
          {label}
        </span>
        <span className="font-mono text-xs tabular-nums">{caption ?? value.toFixed(3)}</span>
      </div>
      <div className="relative mt-2 h-2 w-full bg-secondary">
        <div
          className={cn("cb-grow-x h-full", fill)}
          style={{ width: `${pct}%`, animationDelay: `${delay}ms` }}
        />
        {mark !== undefined && (
          <div
            className="absolute top-[-3px] bottom-[-3px] w-px bg-[var(--accent-axle)]"
            style={{ left: `${Math.min(100, mark * 100)}%` }}
            title={`reference ${mark}`}
          />
        )}
      </div>
    </div>
  );
}

export function Stat({
  value,
  label,
  sub,
  tone = "fg",
}: {
  value: string;
  label: string;
  sub?: string;
  tone?: "axle" | "fg";
}) {
  return (
    <div className="border-l border-border pl-4">
      <div
        className={cn(
          "text-4xl font-bold tabular-nums tracking-tight md:text-5xl",
          tone === "axle" && "text-[var(--accent-axle)]",
        )}
      >
        {value}
      </div>
      <div className="mt-2 font-mono text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
        {label}
      </div>
      {sub && <div className="mt-1 text-xs text-muted-foreground">{sub}</div>}
    </div>
  );
}
