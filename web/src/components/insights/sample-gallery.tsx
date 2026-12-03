"use client";

import { useState } from "react";
import Image from "next/image";

import { StreamIcon } from "@/components/site/stream-icon";
import { WASTE_STREAMS } from "@/lib/waste-data";
import { cn } from "@/lib/utils";

export function SampleGallery() {
  const [active, setActive] = useState(WASTE_STREAMS[0].slug);
  const stream =
    WASTE_STREAMS.find((item) => item.slug === active) ?? WASTE_STREAMS[0];

  return (
    <div>
      <div className="flex flex-wrap gap-1.5">
        {WASTE_STREAMS.map((item) => (
          <button
            key={item.slug}
            type="button"
            onClick={() => setActive(item.slug)}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors",
              active === item.slug
                ? "border-primary/40 bg-primary/10 text-foreground"
                : "border-border/60 bg-background text-muted-foreground hover:bg-muted hover:text-foreground",
            )}
          >
            <span
              className={cn(
                "grid size-4 place-items-center rounded",
                item.tint,
              )}
            >
              <StreamIcon icon={item.icon} className="size-2.5" />
            </span>
            {item.label}
          </button>
        ))}
      </div>

      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        {stream.gallery.map((src, index) => (
          <figure
            key={src}
            className="group relative aspect-[4/3] overflow-hidden rounded-xl border border-border/70 bg-muted"
          >
            <Image
              src={src}
              alt={`${stream.label} sample ${index + 1}`}
              fill
              loading="eager"
              fetchPriority="low"
              sizes="(max-width: 640px) 100vw, 33vw"
              className="object-cover transition-transform duration-500 group-hover:scale-[1.03]"
            />
            <div className="absolute inset-0 bg-gradient-to-t from-black/70 via-transparent to-transparent" />
            <figcaption className="absolute inset-x-3 bottom-2 flex items-center justify-between text-[10px] text-white/80">
              <span>
                {stream.label} · sample {index + 1}
              </span>
              <span className="font-mono text-white/60">
                {stream.metrics.support} test
              </span>
            </figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
}
