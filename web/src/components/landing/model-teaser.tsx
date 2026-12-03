import Link from "next/link";
import { ArrowUpRightIcon } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { SectionHeading } from "@/components/site/section-heading";
import { METRICS, MODEL, pct } from "@/lib/waste-data";

const SPECS = [
  { term: "Backbone", value: "InceptionV3 · ImageNet" },
  { term: "Input", value: "299 × 299 × 3" },
  { term: "Head", value: "GAP → 256 → dropout 0.5 → 9" },
  { term: "Parameters", value: "22.3 million" },
  { term: "Test accuracy", value: pct(METRICS.test.accuracy, 0) },
  { term: "Runtime", value: "Keras 3 · Torch backend" },
];

const LAYERS = [
  { name: "InceptionV3", detail: "frozen · last 5 layers tuned", tone: "bg-primary/15 text-primary" },
  { name: "GlobalAveragePooling2D", detail: "spatial → vector", tone: "bg-chart-2/15 text-chart-2" },
  { name: "Dense · 256", detail: "ReLU", tone: "bg-chart-3/15 text-chart-3" },
  { name: "Dropout", detail: "p = 0.5", tone: "bg-chart-4/15 text-chart-4" },
  { name: "Dense · 9", detail: "softmax", tone: "bg-chart-5/15 text-chart-5" },
];

export function ModelTeaser() {
  return (
    <section className="border-y border-border/60 bg-muted/15 py-20 sm:py-24">
      <div className="container-page grid items-center gap-12 lg:grid-cols-[1fr_1fr]">
        <div>
          <SectionHeading
            eyebrow="Under the hood"
            title={
              <>
                A 22-million-parameter model with a{" "}
                <span className="text-muted-foreground">small, honest head.</span>
              </>
            }
            description="InceptionV3 does the visual heavy lifting. A global-average-pooled head keeps the classifier compact, and the evaluation page publishes the class-level results instead of a single headline number."
          />

          <dl className="mt-8 grid grid-cols-1 gap-x-8 gap-y-3 sm:grid-cols-2">
            {SPECS.map((spec) => (
              <div
                key={spec.term}
                className="flex items-center justify-between gap-4 border-b border-border/50 pb-2 text-sm"
              >
                <dt className="text-muted-foreground">{spec.term}</dt>
                <dd className="text-right font-medium">{spec.value}</dd>
              </div>
            ))}
          </dl>

          <div className="mt-8 flex flex-wrap gap-3">
            <Button nativeButton={false} render={<Link href="/model" />}>
              Read the model card
              <ArrowUpRightIcon className="size-4" />
            </Button>
            <Button variant="outline" nativeButton={false} render={<Link href="/insights" />}>
              See the evaluation
            </Button>
          </div>
        </div>

        <div className="relative">
          <div className="pointer-events-none absolute -inset-6 rounded-3xl bg-gradient-to-br from-primary/10 via-transparent to-chart-2/10 blur-2xl" />
          <div className="relative overflow-hidden rounded-2xl border border-border/70 bg-background/80 shadow-xl backdrop-blur">
            <div className="flex items-center justify-between border-b border-border/60 px-5 py-3">
              <p className="font-mono text-xs text-muted-foreground">
                final_model.h5
              </p>
              <Badge variant="outline" className="gap-1 font-mono text-[10px]">
                {MODEL.sizeMb} MB
              </Badge>
            </div>
            <div className="space-y-2 p-5">
              {LAYERS.map((layer, index) => (
                <div key={layer.name}>
                  <div className="flex items-center justify-between gap-3 rounded-xl border border-border/60 bg-card px-3.5 py-3">
                    <div className="flex items-center gap-3">
                      <span
                        className={`grid size-7 place-items-center rounded-lg font-mono text-[10px] font-semibold ${layer.tone}`}
                      >
                        {index + 1}
                      </span>
                      <div>
                        <p className="font-mono text-xs font-medium">
                          {layer.name}
                        </p>
                        <p className="text-[10px] text-muted-foreground">
                          {layer.detail}
                        </p>
                      </div>
                    </div>
                    <span className="text-[10px] text-muted-foreground">
                      {index === 0 ? "20.3M frozen" : "trainable"}
                    </span>
                  </div>
                  {index < LAYERS.length - 1 ? (
                    <div className="mx-auto h-2 w-px bg-border" />
                  ) : null}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
