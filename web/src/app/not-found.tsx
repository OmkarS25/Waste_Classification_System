import Link from "next/link";
import { ArrowLeftIcon, RecycleIcon } from "lucide-react";

import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <div className="container-page flex min-h-[60vh] flex-col items-center justify-center py-20 text-center">
      <span className="grid size-16 place-items-center rounded-2xl bg-primary/10 text-primary">
        <RecycleIcon className="size-7" />
      </span>
      <p className="mt-6 font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
        404 · not in this bin
      </p>
      <h1 className="mt-3 font-display text-4xl tracking-tight sm:text-5xl">
        This page went to the{" "}
        <span className="italic text-primary">wrong stream.</span>
      </h1>
      <p className="mt-4 max-w-md text-muted-foreground">
        The link is broken or the page has moved. Head back to the overview or
        classify an image instead.
      </p>
      <div className="mt-8 flex flex-wrap justify-center gap-3">
        <Button className="gap-2" nativeButton={false} render={<Link href="/" />}>
          <ArrowLeftIcon className="size-4" />
          Back to overview
        </Button>
        <Button variant="outline" nativeButton={false} render={<Link href="/classify" />}>
          Open the classifier
        </Button>
      </div>
    </div>
  );
}
