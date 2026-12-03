import type { Metadata } from "next";
import Link from "next/link";
import {
  ArrowRightIcon,
  BookOpenIcon,
  RecycleIcon,
  SearchIcon,
  SparklesIcon,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { StreamIcon } from "@/components/site/stream-icon";
import { GuideExplorer } from "@/components/guide/guide-explorer";
import {
  BIN_TONES,
  TIPS,
  WASTE_STREAMS,
  type Bin,
} from "@/lib/waste-data";
import { cn } from "@/lib/utils";

export const metadata: Metadata = {
  title: "Disposal guide",
  description:
    "A practical disposal guide for cardboard, food organics, glass, metal, miscellaneous trash, paper, plastic, textiles and vegetation.",
};

const BIN_GUIDE: Array<{ bin: Bin; body: string }> = [
  {
    bin: "Recycling",
    body: "Clean, empty, loose. Never bag recyclables — the sorting line cannot open bags.",
  },
  {
    bin: "Compost",
    body: "Food scraps and green waste. Keep plastic, ties and packaging out of the organics bin.",
  },
  {
    bin: "Special collection",
    body: "Textiles, e-waste and hazardous items need a drop-off point, not the curb.",
  },
  {
    bin: "Landfill",
    body: "The last resort. If a material cannot be recovered locally, bag it securely.",
  },
];

export default function GuidePage() {
  return (
    <div className="container-page py-10 sm:py-14">
      <div className="max-w-3xl">
        <Badge
          variant="outline"
          className="gap-1.5 rounded-full border-primary/25 bg-primary/5 text-primary"
        >
          <BookOpenIcon className="size-3.5" />
          Disposal guide
        </Badge>
        <h1 className="mt-4 font-display text-4xl leading-[0.98] tracking-tight sm:text-5xl">
          The right bin is a{" "}
          <span className="italic text-primary">learnable skill.</span>
        </h1>
        <p className="mt-4 text-muted-foreground">
          Nine streams, one practical checklist. The classifier gives you a
          starting point; this guide tells you what to do before the material
          reaches the curb.
        </p>
      </div>

      <div className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {BIN_GUIDE.map((item) => (
          <Card key={item.bin} size="sm">
            <CardContent className="pt-1">
              <Badge className={cn("border", BIN_TONES[item.bin])}>
                {item.bin}
              </Badge>
              <p className="mt-2 text-[11px] leading-relaxed text-muted-foreground">
                {item.body}
              </p>
            </CardContent>
          </Card>
        ))}
      </div>

      <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {TIPS.map((tip, index) => (
          <div
            key={tip.title}
            className="rounded-xl border border-border/60 bg-muted/15 p-4"
          >
            <div className="flex items-center gap-2">
              <span className="grid size-7 place-items-center rounded-lg bg-primary/10 font-mono text-[10px] font-semibold text-primary">
                0{index + 1}
              </span>
              <p className="text-xs font-medium">{tip.title}</p>
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-muted-foreground">
              {tip.body}
            </p>
          </div>
        ))}
      </div>

      <div className="mt-12 grid gap-8 lg:grid-cols-[210px_1fr]">
        <aside className="hidden lg:block">
          <div className="sticky top-24">
            <p className="mb-2 inline-flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-[0.18em] text-muted-foreground">
              <SearchIcon className="size-3" />
              Jump to a stream
            </p>
            <nav className="space-y-0.5" aria-label="Waste streams">
              {WASTE_STREAMS.map((stream) => (
                <a
                  key={stream.slug}
                  href={`#${stream.slug}`}
                  className="group flex items-center gap-2 rounded-lg px-2 py-1.5 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                >
                  <span
                    className={cn(
                      "grid size-5 shrink-0 place-items-center rounded",
                      stream.tint,
                    )}
                  >
                    <StreamIcon icon={stream.icon} className="size-3" />
                  </span>
                  <span className="truncate">{stream.label}</span>
                  <span className="ml-auto text-[9px] opacity-60">
                    {stream.count}
                  </span>
                </a>
              ))}
            </nav>

            <div className="mt-5 rounded-xl border border-primary/20 bg-primary/5 p-3">
              <span className="inline-flex items-center gap-1.5 text-[10px] font-medium text-primary">
                <SparklesIcon className="size-3" />
                Unsure?
              </span>
              <p className="mt-1.5 text-[10px] leading-relaxed text-muted-foreground">
                Run the image through the classifier before you commit it to a
                bin.
              </p>
              <Button
                size="xs"
                className="mt-2 w-full gap-1"
                nativeButton={false} render={<Link href="/classify" />}
              >
                Open classifier
              </Button>
            </div>
          </div>
        </aside>

        <div>
          <GuideExplorer />
        </div>
      </div>

      <section className="mt-16 rounded-2xl border border-primary/20 bg-gradient-to-br from-primary/10 via-background to-chart-2/10 p-6 sm:p-8">
        <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-start gap-4">
            <span className="grid size-11 shrink-0 place-items-center rounded-xl bg-primary/15 text-primary">
              <RecycleIcon className="size-5" />
            </span>
            <div>
              <h2 className="font-display text-2xl tracking-tight">
                Still holding an ambiguous item?
              </h2>
              <p className="mt-1 max-w-xl text-sm text-muted-foreground">
                Let the model rank the nine streams for you, then use this guide
                to prepare the material correctly.
              </p>
            </div>
          </div>
          <Button className="gap-1.5" nativeButton={false} render={<Link href="/classify" />}>
            Classify it
            <ArrowRightIcon className="size-4" />
          </Button>
        </div>
      </section>
    </div>
  );
}
