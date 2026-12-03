import Image from "next/image";
import Link from "next/link";
import { ArrowRightIcon, ArrowUpRightIcon } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { StreamIcon } from "@/components/site/stream-icon";
import { SectionHeading } from "@/components/site/section-heading";
import {
  BIN_TONES,
  WASTE_STREAMS,
  formatCount,
  pct,
} from "@/lib/waste-data";

export function StreamGrid() {
  return (
    <section className="container-page py-20 sm:py-24">
      <div className="flex flex-col gap-6 sm:flex-row sm:items-end sm:justify-between">
        <SectionHeading
          eyebrow="Nine streams"
          title={
            <>
              One model.{" "}
              <span className="text-muted-foreground">Nine very different materials.</span>
            </>
          }
          description="Each class has its own visual logic, its own bin, and its own preparation rules. Open a stream to see the sample images and the metrics behind it."
        />
        <Link
          href="/guide"
          className="inline-flex shrink-0 items-center gap-1.5 text-sm font-medium text-primary underline-offset-4 hover:underline"
        >
          Open the disposal guide
          <ArrowUpRightIcon className="size-4" />
        </Link>
      </div>

      <div className="mt-10 grid grid-cols-2 gap-3 sm:gap-4 lg:grid-cols-3">
        {WASTE_STREAMS.map((stream) => (
          <Link
            key={stream.slug}
            id={stream.slug}
            href={`/guide#${stream.slug}`}
            className="group relative overflow-hidden rounded-2xl border border-border/70 bg-card transition-all duration-300 hover:-translate-y-1 hover:border-primary/30 hover:shadow-xl hover:shadow-primary/5"
          >
            <div className="relative aspect-[5/3] overflow-hidden">
              <Image
                src={stream.sample}
                alt={`${stream.label} sample from the RealWaste dataset`}
                fill
                loading="eager"
                fetchPriority="low"
                sizes="(max-width: 640px) 50vw, (max-width: 1024px) 50vw, 33vw"
                className="object-cover transition-transform duration-500 group-hover:scale-[1.04]"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-black/80 via-black/20 to-transparent" />
              <Badge
                variant="outline"
                className={`absolute left-2 top-2 h-5 border text-[9px] backdrop-blur-md sm:left-3 sm:top-3 sm:h-6 sm:text-[10px] ${BIN_TONES[stream.bin]}`}
              >
                {stream.bin}
              </Badge>
              <div className="absolute inset-x-2 bottom-2 flex items-end justify-between gap-2 sm:inset-x-3 sm:bottom-3 sm:gap-3">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 text-white sm:gap-2">
                    <span className="grid size-6 place-items-center rounded-md bg-white/15 backdrop-blur sm:size-7 sm:rounded-lg">
                      <StreamIcon icon={stream.icon} className="size-3 sm:size-3.5" />
                    </span>
                    <p className="truncate font-display text-base leading-none sm:text-xl">
                      {stream.label}
                    </p>
                  </div>
                  <p className="mt-1 hidden text-xs text-white/70 sm:block">
                    {stream.short}
                  </p>
                </div>
                <span className="shrink-0 rounded-md border border-white/20 bg-black/30 px-1 py-0.5 font-mono text-[9px] text-white/80 backdrop-blur sm:px-1.5 sm:text-[10px]">
                  F1 {pct(stream.metrics.f1, 0)}
                </span>
              </div>
            </div>
            <div className="flex items-center justify-between px-2.5 py-2.5 text-[10px] sm:px-4 sm:py-3 sm:text-xs">
              <span className="truncate text-muted-foreground">
                <span className="hidden sm:inline">{formatCount(stream.count)} images · </span>
                {pct(stream.metrics.f1)} F1
              </span>
              <span className="inline-flex shrink-0 items-center gap-1 font-medium text-primary">
                Guide
                <ArrowRightIcon className="size-3 transition-transform group-hover:translate-x-0.5" />
              </span>
            </div>
          </Link>
        ))}
      </div>
    </section>
  );
}
