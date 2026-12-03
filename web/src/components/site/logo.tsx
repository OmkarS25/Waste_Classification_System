import Link from "next/link";
import { RecycleIcon } from "lucide-react";

import { cn } from "@/lib/utils";

export function Logo({
  className,
  compact = false,
}: {
  className?: string;
  compact?: boolean;
}) {
  return (
    <Link
      href="/"
      className={cn(
        "group flex items-center gap-2.5 rounded-lg outline-none focus-visible:ring-3 focus-visible:ring-ring/50",
        className,
      )}
      aria-label="EcoLens home"
    >
      <span className="relative grid size-9 shrink-0 place-items-center overflow-hidden rounded-xl bg-gradient-to-br from-primary via-primary to-chart-2 text-primary-foreground shadow-sm ring-1 ring-primary/30 transition-transform duration-300 group-hover:-rotate-6">
        <RecycleIcon className="size-5" strokeWidth={2.2} />
        <span className="absolute inset-0 rounded-xl ring-1 ring-inset ring-white/25" />
        <span className="absolute -top-6 -right-6 size-10 rounded-full bg-white/20 blur-md" />
      </span>
      {!compact ? (
        <span className="flex flex-col leading-none">
          <span className="font-display text-xl tracking-tight text-foreground">
            EcoLens
          </span>
          <span className="mt-1 text-[9px] font-medium uppercase tracking-[0.22em] text-muted-foreground">
            waste intelligence
          </span>
        </span>
      ) : null}
    </Link>
  );
}
