import Image from "next/image";
import Link from "next/link";
import {
  ArrowRightIcon,
  CheckIcon,
  DatabaseIcon,
  ScanLineIcon,
  SparklesIcon,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { GITHUB_URL } from "@/lib/waste-data";

const BARS = [
  { label: "Plastic", value: 95.1, width: "95.1%", tone: "bg-emerald-400" },
  { label: "Glass", value: 3.3, width: "3.3%", tone: "bg-sky-400" },
  { label: "Metal", value: 1.3, width: "1.3%", tone: "bg-slate-300" },
];

const TRUST = [
  "82% held-out accuracy",
  "~200 ms inference",
  "Runs on your machine",
];

export function Hero() {
  return (
    <section className="relative overflow-hidden">
      <div className="pointer-events-none absolute inset-0 -z-10">
        <div className="absolute inset-0 bg-grid opacity-[0.32] [mask-image:radial-gradient(ellipse_65%_55%_at_50%_0%,#000_15%,transparent_75%)]" />
        <div className="absolute -top-48 left-1/2 h-[40rem] w-[64rem] -translate-x-1/2 rounded-full bg-primary/15 blur-3xl" />
        <div className="absolute top-24 -right-24 size-72 rounded-full bg-chart-2/10 blur-3xl" />
      </div>

      <div className="container-page grid items-center gap-14 pb-16 pt-14 lg:grid-cols-[1.02fr_0.98fr] lg:gap-10 lg:pb-24 lg:pt-20">
        <div className="animate-fade-up">
          <Badge
            variant="outline"
            className="h-7 gap-2 rounded-full border-border/70 bg-background/70 px-3 text-[11px] font-medium text-muted-foreground backdrop-blur"
          >
            <span className="relative flex size-2">
              <span className="absolute inline-flex size-full animate-ping rounded-full bg-emerald-500 opacity-60" />
              <span className="relative inline-flex size-2 rounded-full bg-emerald-500" />
            </span>
            RealWaste · 4,752 images · 9 material streams
          </Badge>

          <h1 className="mt-6 font-display text-[3.4rem] leading-[0.92] tracking-[-0.02em] text-balance sm:text-6xl lg:text-[4.4rem]">
            Sort waste at the{" "}
            <span className="italic text-primary">speed of sight.</span>
          </h1>

          <p className="mt-6 max-w-xl text-lg leading-relaxed text-muted-foreground">
            Point a camera at a piece of waste. EcoLens identifies its material
            stream, shows the full probability breakdown, and tells you exactly
            how to dispose of it — no guesswork, no greenwashing.
          </p>

          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Button
              size="lg"
              className="h-11 gap-2 rounded-xl px-5 text-[0.95rem] shadow-sm"
              nativeButton={false} render={<Link href="/classify" />}
            >
              <ScanLineIcon className="size-4" />
              Classify an image
              <ArrowRightIcon className="size-4" />
            </Button>
            <Button
              size="lg"
              variant="outline"
              className="h-11 gap-2 rounded-xl px-5 text-[0.95rem]"
              nativeButton={false} render={<Link href="/insights" />}
            >
              Explore the data
            </Button>
          </div>

          <ul className="mt-7 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted-foreground">
            {TRUST.map((item) => (
              <li key={item} className="inline-flex items-center gap-1.5">
                <CheckIcon className="size-3.5 text-primary" />
                {item}
              </li>
            ))}
          </ul>

          <div className="mt-8 flex items-center gap-3 text-xs text-muted-foreground">
            <a
              href={GITHUB_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 underline-offset-4 transition-colors hover:text-foreground hover:underline"
            >
              <DatabaseIcon className="size-3.5" />
              Dataset source
            </a>
            <span className="size-1 rounded-full bg-border" />
            <span>InceptionV3 · Keras 3 · FastAPI</span>
          </div>
        </div>

        <div className="relative mx-auto w-full max-w-lg lg:max-w-none">
          <div className="pointer-events-none absolute -inset-8 rounded-[2.5rem] bg-gradient-to-tr from-primary/20 via-chart-2/10 to-transparent blur-2xl" />

          <div className="relative overflow-hidden rounded-2xl border border-border/70 bg-card shadow-2xl shadow-primary/10">
            <div className="flex items-center justify-between border-b border-border/60 px-4 py-3">
              <div className="flex items-center gap-2 text-xs font-medium">
                <span className="relative flex size-2">
                  <span className="absolute inline-flex size-full animate-ping rounded-full bg-emerald-500 opacity-60" />
                  <span className="relative inline-flex size-2 rounded-full bg-emerald-500" />
                </span>
                Live scan
                <span className="text-muted-foreground">/ upload-0042.jpg</span>
              </div>
              <Badge variant="outline" className="gap-1 text-[10px]">
                <SparklesIcon className="size-3" />
                InceptionV3
              </Badge>
            </div>

            <div className="relative aspect-[4/3] overflow-hidden bg-muted">
              <Image
                src="/samples/water_bottle.jpg"
                alt="A plastic water bottle being scanned by the EcoLens classifier"
                fill
                priority
                sizes="(max-width: 1024px) 100vw, 520px"
                className="object-cover"
              />
              <div className="absolute inset-0 bg-gradient-to-t from-black/75 via-black/10 to-transparent" />

              <div className="pointer-events-none absolute inset-x-0 top-0 h-28 animate-scan bg-gradient-to-b from-transparent via-emerald-300/25 to-transparent">
                <div className="absolute inset-x-8 bottom-0 h-px bg-gradient-to-r from-transparent via-emerald-300 to-transparent shadow-[0_0_18px_2px] shadow-emerald-300/70" />
              </div>

              <div className="absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full border border-white/20 bg-black/40 px-2.5 py-1 text-[10px] font-medium uppercase tracking-[0.16em] text-white backdrop-blur">
                <ScanLineIcon className="size-3 text-emerald-300" />
                Detecting
              </div>

              <span className="absolute left-3 top-14 size-5 rounded-tl-md border-l-2 border-t-2 border-white/70" />
              <span className="absolute right-3 top-14 size-5 rounded-tr-md border-r-2 border-t-2 border-white/70" />
              <span className="absolute bottom-28 left-3 size-5 rounded-bl-md border-b-2 border-l-2 border-white/70" />
              <span className="absolute bottom-28 right-3 size-5 rounded-br-md border-b-2 border-r-2 border-white/70" />

              <div className="absolute inset-x-4 bottom-4 rounded-xl border border-white/15 bg-black/55 p-3.5 backdrop-blur-md">
                <div className="flex items-end justify-between gap-3">
                  <div>
                    <p className="text-[10px] uppercase tracking-[0.18em] text-white/55">
                      Top prediction
                    </p>
                    <p className="font-display text-3xl leading-none text-white">
                      Plastic
                    </p>
                  </div>
                  <div className="text-right">
                    <p className="text-[10px] uppercase tracking-[0.18em] text-white/55">
                      Confidence
                    </p>
                    <p className="text-2xl font-semibold leading-none text-emerald-300">
                      95.1%
                    </p>
                  </div>
                </div>
                <div className="mt-3 space-y-1.5">
                  {BARS.map((bar) => (
                    <div key={bar.label} className="flex items-center gap-2">
                      <span className="w-12 text-[10px] text-white/60">
                        {bar.label}
                      </span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/15">
                        <div
                          className={`h-full rounded-full ${bar.tone}`}
                          style={{ width: bar.width }}
                        />
                      </div>
                      <span className="w-9 text-right font-mono text-[10px] text-white/60">
                        {bar.value}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          <div className="absolute -left-4 top-24 hidden animate-float rounded-xl border border-border/70 bg-card/90 px-3 py-2 shadow-lg backdrop-blur sm:block [animation-delay:-2s]">
            <p className="text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
              Matched bin
            </p>
            <p className="mt-0.5 text-sm font-medium text-emerald-600 dark:text-emerald-400">
              Recycling
            </p>
          </div>

          <div className="absolute -right-3 bottom-32 hidden animate-float rounded-xl border border-border/70 bg-card/90 px-3 py-2 shadow-lg backdrop-blur sm:block [animation-delay:-5s]">
            <p className="text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
              Next best
            </p>
            <p className="mt-0.5 text-sm font-medium">Glass · 3.3%</p>
          </div>
        </div>
      </div>
    </section>
  );
}
