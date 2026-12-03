"use client";

import { useMemo, useState } from "react";
import Image from "next/image";
import Link from "next/link";
import {
  ArrowRightIcon,
  CheckIcon,
  LightbulbIcon,
  SearchIcon,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
} from "@/components/ui/card";
import {
  Empty,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import { Input } from "@/components/ui/input";
import { StreamIcon } from "@/components/site/stream-icon";
import {
  BIN_TONES,
  WASTE_STREAMS,
  pct,
  type Bin,
} from "@/lib/waste-data";
import { cn } from "@/lib/utils";

const BINS: Array<Bin | "All"> = [
  "All",
  "Recycling",
  "Compost",
  "Special collection",
  "Landfill",
];

export function GuideExplorer() {
  const [query, setQuery] = useState("");
  const [bin, setBin] = useState<Bin | "All">("All");

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return WASTE_STREAMS.filter((stream) => {
      const matchesBin = bin === "All" || stream.bin === bin;
      const haystack = [
        stream.label,
        stream.short,
        stream.description,
        ...stream.examples,
      ]
        .join(" ")
        .toLowerCase();
      return matchesBin && (!needle || haystack.includes(needle));
    });
  }, [bin, query]);

  return (
    <div>
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative w-full sm:max-w-xs">
          <SearchIcon className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
          <Input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search materials or examples…"
            className="h-9 pl-8"
            aria-label="Search materials"
          />
        </div>
        <div className="flex flex-wrap gap-1.5">
          {BINS.map((option) => (
            <button
              key={option}
              type="button"
              onClick={() => setBin(option)}
              className={cn(
                "rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors",
                bin === option
                  ? "border-primary/40 bg-primary/10 text-foreground"
                  : "border-border/60 bg-background text-muted-foreground hover:bg-muted hover:text-foreground",
              )}
            >
              {option}
            </button>
          ))}
        </div>
      </div>

      {filtered.length === 0 ? (
        <Empty className="mt-6 border border-dashed">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <SearchIcon />
            </EmptyMedia>
            <EmptyTitle>No streams match that search</EmptyTitle>
            <EmptyDescription>
              Try a material name like “glass”, or clear the bin filter.
            </EmptyDescription>
          </EmptyHeader>
        </Empty>
      ) : (
        <div className="mt-6 grid gap-4 md:grid-cols-2">
          {filtered.map((stream) => (
            <Card
              key={stream.slug}
              id={stream.slug}
              className="scroll-mt-24 overflow-hidden pt-0"
            >
              <div className="relative aspect-[16/7] overflow-hidden">
                <Image
                  src={stream.sample}
                  alt={`${stream.label} sample`}
                  fill
                  loading="eager"
                  fetchPriority="low"
                  sizes="(max-width: 768px) 100vw, 50vw"
                  className="object-cover"
                />
                <div className="absolute inset-0 bg-gradient-to-t from-black/85 via-black/20 to-transparent" />
                <Badge
                  className={`absolute left-3 top-3 border ${BIN_TONES[stream.bin]}`}
                >
                  {stream.bin}
                </Badge>
                <div className="absolute inset-x-4 bottom-3 flex items-end justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2 text-white">
                      <span className="grid size-7 place-items-center rounded-lg bg-white/15 backdrop-blur">
                        <StreamIcon icon={stream.icon} className="size-3.5" />
                      </span>
                      <h2 className="font-display text-2xl leading-none">
                        {stream.label}
                      </h2>
                    </div>
                    <p className="mt-1 text-[11px] text-white/70">
                      {stream.short}
                    </p>
                  </div>
                  <span className="rounded-md border border-white/20 bg-black/30 px-1.5 py-0.5 font-mono text-[10px] text-white/80 backdrop-blur">
                    F1 {pct(stream.metrics.f1, 0)}
                  </span>
                </div>
              </div>

              <CardContent className="space-y-4">
                <p className="text-sm leading-relaxed text-muted-foreground">
                  {stream.description}
                </p>

                <div className="flex flex-wrap gap-1.5">
                  {stream.examples.map((example) => (
                    <Badge key={example} variant="outline" className="text-[10px]">
                      {example}
                    </Badge>
                  ))}
                </div>

                <div>
                  <p className="text-[10px] font-semibold uppercase tracking-[0.16em] text-muted-foreground">
                    Before it goes in
                  </p>
                  <ul className="mt-2 space-y-1.5">
                    {stream.prep.map((step) => (
                      <li
                        key={step}
                        className="flex items-start gap-2 text-xs leading-relaxed"
                      >
                        <CheckIcon className="mt-0.5 size-3.5 shrink-0 text-primary" />
                        {step}
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="flex gap-2 rounded-lg border border-primary/20 bg-primary/5 p-3">
                  <LightbulbIcon className="mt-0.5 size-4 shrink-0 text-primary" />
                  <p className="text-[11px] leading-relaxed text-muted-foreground">
                    {stream.tip}
                  </p>
                </div>

                <div className="flex items-center justify-between border-t border-border/60 pt-3">
                  <span className="text-[10px] text-muted-foreground">
                    {stream.count} training images
                  </span>
                  <Button
                    variant="link"
                    size="xs"
                    className="gap-1"
                    nativeButton={false} render={<Link href={`/classify?sample=${stream.slug}`} />}
                  >
                    Classify one
                    <ArrowRightIcon className="size-3" />
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
