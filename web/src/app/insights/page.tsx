import type { Metadata } from "next";
import Link from "next/link";
import {
  ArrowRightIcon,
  ChartColumnIcon,
  CircleAlertIcon,
  DatabaseIcon,
  LayersIcon,
  ScaleIcon,
  SparklesIcon,
  TargetIcon,
} from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { StreamIcon } from "@/components/site/stream-icon";
import { SectionHeading } from "@/components/site/section-heading";
import {
  DistributionBarChart,
  DistributionDonut,
  F1Chart,
} from "@/components/insights/distribution-charts";
import { SampleGallery } from "@/components/insights/sample-gallery";
import {
  DATASET,
  METRICS,
  WASTE_STREAMS,
  formatCount,
  pct,
} from "@/lib/waste-data";
import { cn } from "@/lib/utils";

export const metadata: Metadata = {
  title: "Dataset insights",
  description:
    "Explore the RealWaste class distribution, the stratified split, per-class precision and recall, and the sample images behind the nine-stream classifier.",
};

const maxCount = Math.max(...WASTE_STREAMS.map((stream) => stream.count));
const minCount = Math.min(...WASTE_STREAMS.map((stream) => stream.count));
const imbalance = (maxCount / minCount).toFixed(1);

const FAILURE_MODES = [
  {
    label: "Plastic",
    issue: "Recall 67%",
    body: "Transparent film and multilayer packaging often share visual cues with Glass or Miscellaneous Trash.",
  },
  {
    label: "Food Organics",
    issue: "Recall 68%",
    body: "Loose scraps mix with Vegetation and soiled Paper. Compostable packaging is especially ambiguous.",
  },
  {
    label: "Miscellaneous Trash",
    issue: "F1 0.70",
    body: "The catch-all class has no single visual signature, so its errors are the hardest to characterise.",
  },
];

function f1Tone(value: number) {
  if (value >= 0.85) {
    return "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300";
  }
  if (value >= 0.75) {
    return "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300";
  }
  return "border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300";
}

export default function InsightsPage() {
  const stats = [
    {
      icon: DatabaseIcon,
      value: formatCount(DATASET.totalImages),
      label: "images",
      hint: "RealWaste, landfill-collected",
    },
    {
      icon: LayersIcon,
      value: String(DATASET.classes),
      label: "material streams",
      hint: "cardboard → vegetation",
    },
    {
      icon: ScaleIcon,
      value: `${imbalance}×`,
      label: "class imbalance",
      hint: "largest vs smallest stream",
    },
    {
      icon: TargetIcon,
      value: pct(METRICS.test.accuracy, 0),
      label: "test accuracy",
      hint: "476 held-out images",
    },
  ];

  return (
    <div className="container-page py-10 sm:py-14">
      <div className="max-w-3xl">
        <Badge
          variant="outline"
          className="gap-1.5 rounded-full border-primary/25 bg-primary/5 text-primary"
        >
          <ChartColumnIcon className="size-3.5" />
          Exploratory data analysis
        </Badge>
        <h1 className="mt-4 font-display text-4xl leading-[0.98] tracking-tight sm:text-5xl">
          The dataset behind the{" "}
          <span className="italic text-primary">predictions.</span>
        </h1>
        <p className="mt-4 text-muted-foreground">
          {DATASET.description} Every chart here is computed from the class
          counts and the held-out evaluation in the training notebook.
        </p>
        <div className="mt-5 flex flex-wrap gap-1.5">
          <Badge variant="outline">RealWaste</Badge>
          <Badge variant="outline">9 classes</Badge>
          <Badge variant="outline">stratified 80 / 10 / 10</Badge>
          <Badge variant="outline">random_state 42</Badge>
        </div>
      </div>

      <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {stats.map((stat) => (
          <Card key={stat.label} size="sm">
            <CardHeader>
              <span className="grid size-9 place-items-center rounded-lg bg-primary/10 text-primary">
                <stat.icon className="size-4" />
              </span>
            </CardHeader>
            <CardContent>
              <p className="font-display text-3xl leading-none">{stat.value}</p>
              <p className="mt-1.5 text-xs font-medium">{stat.label}</p>
              <p className="mt-0.5 text-[10px] text-muted-foreground">
                {stat.hint}
              </p>
            </CardContent>
          </Card>
        ))}
      </div>

      <div className="mt-6 grid gap-4 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader>
            <CardTitle>Images per class</CardTitle>
            <CardDescription>
              Plastic has almost three times the images of Textile Trash.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <DistributionBarChart />
          </CardContent>
        </Card>
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Share of the dataset</CardTitle>
            <CardDescription>
              Counts sorted by the original folder names.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <DistributionDonut />
          </CardContent>
        </Card>
      </div>

      <Alert className="mt-4 border-amber-500/30 bg-amber-500/10">
        <CircleAlertIcon />
        <AlertTitle>Class imbalance is part of the model card</AlertTitle>
        <AlertDescription>
          {DATASET.imbalance} The evaluation deliberately reports per-class
          precision and recall so a strong Plastic score cannot hide a weak
          Food Organics recall.
        </AlertDescription>
      </Alert>

      <div className="mt-16 grid gap-8 lg:grid-cols-[0.8fr_1.2fr]">
        <SectionHeading
          eyebrow="Evaluation"
          title={
            <>
              82% overall.{" "}
              <span className="text-muted-foreground">0.82 macro F1.</span>
            </>
          }
          description="The test split was never seen during training. Accuracy is the headline; the per-class table is the useful part."
        />
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-2 xl:grid-cols-4">
          {[
            { label: "Accuracy", value: pct(METRICS.test.accuracy, 0) },
            { label: "Macro F1", value: METRICS.test.macroF1.toFixed(2) },
            { label: "Weighted F1", value: METRICS.test.weightedF1.toFixed(2) },
            { label: "Test images", value: String(METRICS.test.support) },
          ].map((metric) => (
            <div
              key={metric.label}
              className="rounded-xl border border-border/70 bg-card p-4"
            >
              <p className="font-display text-3xl leading-none">
                {metric.value}
              </p>
              <p className="mt-1.5 text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
                {metric.label}
              </p>
            </div>
          ))}
        </div>
      </div>

      <div className="mt-6 grid gap-4 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader>
            <CardTitle>Per-class F1 score</CardTitle>
            <CardDescription>
              Dashed line marks the 0.82 macro average.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <F1Chart />
          </CardContent>
        </Card>

        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Where it fails</CardTitle>
            <CardDescription>
              The three weakest classes, in plain language.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {FAILURE_MODES.map((mode) => {
              const stream = WASTE_STREAMS.find(
                (item) => item.label === mode.label,
              );
              return (
                <div
                  key={mode.label}
                  className="rounded-lg border border-border/60 bg-muted/20 p-3"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-2 text-xs font-medium">
                      {stream ? (
                        <span
                          className={cn(
                            "grid size-6 place-items-center rounded-md",
                            stream.tint,
                          )}
                        >
                          <StreamIcon
                            icon={stream.icon}
                            className="size-3"
                          />
                        </span>
                      ) : null}
                      {mode.label}
                    </span>
                    <Badge variant="outline" className="text-[10px]">
                      {mode.issue}
                    </Badge>
                  </div>
                  <p className="mt-2 text-[11px] leading-relaxed text-muted-foreground">
                    {mode.body}
                  </p>
                </div>
              );
            })}
          </CardContent>
        </Card>
      </div>

      <Card className="mt-4">
        <CardHeader>
          <CardTitle>Full classification report</CardTitle>
          <CardDescription>
            Held-out test set · {METRICS.test.support} images · Keras 3
            evaluation.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Class</TableHead>
                  <TableHead>Precision</TableHead>
                  <TableHead>Recall</TableHead>
                  <TableHead>F1</TableHead>
                  <TableHead className="text-right">Support</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {WASTE_STREAMS.map((stream) => (
                  <TableRow key={stream.slug}>
                    <TableCell>
                      <span className="inline-flex items-center gap-2 text-xs font-medium">
                        <span
                          className={cn(
                            "grid size-6 place-items-center rounded-md",
                            stream.tint,
                          )}
                        >
                          <StreamIcon icon={stream.icon} className="size-3" />
                        </span>
                        {stream.label}
                      </span>
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {pct(stream.metrics.precision)}
                    </TableCell>
                    <TableCell className="font-mono text-xs">
                      {pct(stream.metrics.recall)}
                    </TableCell>
                    <TableCell>
                      <Badge
                        variant="outline"
                        className={cn("font-mono", f1Tone(stream.metrics.f1))}
                      >
                        {pct(stream.metrics.f1)}
                      </Badge>
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs text-muted-foreground">
                      {stream.metrics.support}
                    </TableCell>
                  </TableRow>
                ))}
                <TableRow>
                  <TableCell className="font-medium">Macro average</TableCell>
                  <TableCell className="font-mono text-xs">81%</TableCell>
                  <TableCell className="font-mono text-xs">83%</TableCell>
                  <TableCell>
                    <Badge
                      variant="outline"
                      className={cn("font-mono", f1Tone(0.82))}
                    >
                      82%
                    </Badge>
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs text-muted-foreground">
                    {METRICS.test.support}
                  </TableCell>
                </TableRow>
              </TableBody>
            </Table>
          </div>
        </CardContent>
      </Card>

      <Card className="mt-6">
        <CardHeader>
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <CardTitle>Sample gallery</CardTitle>
              <CardDescription>
                Three images per stream, straight from the dataset folder.
              </CardDescription>
            </div>
            <Badge variant="outline" className="w-fit">
              <SparklesIcon className="size-3" />
              Real landfill conditions
            </Badge>
          </div>
        </CardHeader>
        <CardContent>
          <SampleGallery />
        </CardContent>
      </Card>

      <div className="mt-8 flex flex-wrap gap-3">
        <Button className="gap-1.5" nativeButton={false} render={<Link href="/classify" />}>
          Try the classifier
          <ArrowRightIcon className="size-4" />
        </Button>
        <Button variant="outline" nativeButton={false} render={<Link href="/model" />}>
          Read the model card
        </Button>
      </div>
    </div>
  );
}
