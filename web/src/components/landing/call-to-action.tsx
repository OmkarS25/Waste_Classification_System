import Link from "next/link";
import { ArrowRightIcon, ScanLineIcon } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";

export function CallToAction() {
  return (
    <section className="container-page pb-8 pt-4">
      <div className="relative overflow-hidden rounded-3xl border border-primary/20 bg-gradient-to-br from-primary/15 via-background to-chart-2/10 px-6 py-14 text-center sm:px-12 sm:py-20">
        <div className="pointer-events-none absolute inset-0 bg-grid opacity-30 [mask-image:radial-gradient(ellipse_60%_60%_at_50%_50%,#000,transparent_80%)]" />
        <div className="pointer-events-none absolute -top-24 left-1/2 size-72 -translate-x-1/2 rounded-full bg-primary/20 blur-3xl" />

        <div className="relative mx-auto max-w-2xl">
          <Badge
            variant="outline"
            className="rounded-full border-primary/30 bg-background/60 text-[11px] backdrop-blur"
          >
            No account · runs locally · open source dataset
          </Badge>
          <h2 className="mt-5 font-display text-4xl leading-[1.02] tracking-tight sm:text-5xl">
            Try it on the nearest{" "}
            <span className="italic text-primary">piece of waste.</span>
          </h2>
          <p className="mx-auto mt-4 max-w-lg text-muted-foreground">
            Upload a photo, use an example, or open the webcam. You will get a
            ranked prediction and a disposal checklist in under a second.
          </p>
          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <Button
              size="lg"
              className="h-11 gap-2 rounded-xl px-5"
              nativeButton={false} render={<Link href="/classify" />}
            >
              <ScanLineIcon className="size-4" />
              Open the classifier
              <ArrowRightIcon className="size-4" />
            </Button>
            <Button
              size="lg"
              variant="outline"
              className="h-11 rounded-xl px-5"
              nativeButton={false} render={<Link href="/guide" />}
            >
              Browse the disposal guide
            </Button>
          </div>
        </div>
      </div>
    </section>
  );
}
