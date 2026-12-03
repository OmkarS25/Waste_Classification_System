import {
  BarChart3Icon,
  LockIcon,
  RecycleIcon,
  ScanLineIcon,
  SparklesIcon,
  TerminalIcon,
} from "lucide-react";

import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { IconTile } from "@/components/reui/icon-tile";
import { SectionHeading } from "@/components/site/section-heading";
import { WASTE_STREAMS, formatCount } from "@/lib/waste-data";

const MAX_COUNT = Math.max(...WASTE_STREAMS.map((stream) => stream.count));

const RESULT_ROWS = [
  { label: "Plastic", value: 95.1, width: "95%", tone: "bg-emerald-500" },
  { label: "Glass", value: 3.3, width: "22%", tone: "bg-sky-500" },
  { label: "Metal", value: 1.3, width: "9%", tone: "bg-slate-400" },
  { label: "Paper", value: 0.2, width: "4%", tone: "bg-blue-400" },
];

export function FeatureBento() {
  return (
    <section className="border-y border-border/60 bg-muted/15 py-20 sm:py-24">
      <div className="container-page">
        <SectionHeading
          align="center"
          eyebrow="The rebuild"
          title={
            <>
              The model was the science.{" "}
              <span className="text-muted-foreground">The product is the upgrade.</span>
            </>
          }
          description="A Streamlit demo became a real web product: a fast classifier, honest metrics, guided disposal, dark mode and a keyboard-first interface."
          className="mx-auto"
        />

        <div className="mt-12 grid gap-4 md:grid-cols-6">
          <Card className="md:col-span-3">
            <CardHeader>
              <div className="flex items-center justify-between gap-3">
                <IconTile variant="soft" size="lg" className="text-primary">
                  <ScanLineIcon />
                </IconTile>
                <Badge variant="outline" className="font-mono text-[10px]">
                  softmax · 9 classes
                </Badge>
              </div>
              <CardTitle className="mt-2 text-lg">
                A classifier that shows its work
              </CardTitle>
              <CardDescription>
                Every prediction ships with the full probability distribution,
                latency and the exact model that produced it.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-2.5 rounded-xl border border-border/60 bg-background/60 p-3">
                {RESULT_ROWS.map((row) => (
                  <div key={row.label} className="flex items-center gap-3">
                    <span className="w-14 text-xs text-muted-foreground">
                      {row.label}
                    </span>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                      <div
                        className={`h-full rounded-full ${row.tone}`}
                        style={{ width: row.width }}
                      />
                    </div>
                    <span className="w-10 text-right font-mono text-[10px] text-muted-foreground">
                      {row.value}%
                    </span>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>

          <Card className="md:col-span-3">
            <CardHeader>
              <div className="flex items-center justify-between gap-3">
                <IconTile variant="soft" size="lg" className="text-chart-2">
                  <BarChart3Icon />
                </IconTile>
                <Badge variant="outline" className="font-mono text-[10px]">
                  {formatCount(4752)} images
                </Badge>
              </div>
              <CardTitle className="mt-2 text-lg">
                Dataset transparency, not hand-waving
              </CardTitle>
              <CardDescription>
                The class imbalance is part of the story. Plastic and Metal
                dominate; Textile Trash is the smallest stream.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex h-28 items-end gap-1.5 rounded-xl border border-border/60 bg-background/60 p-3">
                {WASTE_STREAMS.map((stream) => (
                  <div
                    key={stream.slug}
                    className="group relative flex-1 rounded-t-sm transition-all hover:opacity-80"
                    style={{
                      height: `${Math.max((stream.count / MAX_COUNT) * 100, 12)}%`,
                      backgroundColor: stream.color,
                    }}
                    title={`${stream.label}: ${formatCount(stream.count)}`}
                  />
                ))}
              </div>
              <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-muted-foreground">
                <span>Plastic 921</span>
                <span>Metal 790</span>
                <span>Paper 500</span>
                <span>Textile 318</span>
              </div>
            </CardContent>
          </Card>

          <Card className="md:col-span-2">
            <CardHeader>
              <IconTile variant="soft" size="lg" className="text-emerald-500">
                <RecycleIcon />
              </IconTile>
              <CardTitle className="mt-2 text-lg">
                Guidance, not just a label
              </CardTitle>
              <CardDescription>
                Every stream maps to a bin, a preparation checklist and a
                practical tip.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex flex-wrap gap-1.5">
                {["Recycling", "Compost", "Special collection", "Landfill"].map(
                  (bin) => (
                    <Badge key={bin} variant="outline" className="text-[10px]">
                      {bin}
                    </Badge>
                  ),
                )}
              </div>
            </CardContent>
          </Card>

          <Card className="md:col-span-2">
            <CardHeader>
              <IconTile variant="soft" size="lg" className="text-chart-4">
                <LockIcon />
              </IconTile>
              <CardTitle className="mt-2 text-lg">Private by default</CardTitle>
              <CardDescription>
                Images are decoded in memory and discarded. Feedback is opt-in
                and stored locally.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <p className="font-mono text-[11px] text-muted-foreground">
                no uploads to third parties
              </p>
            </CardContent>
          </Card>

          <Card className="md:col-span-2">
            <CardHeader>
              <IconTile variant="soft" size="lg" className="text-chart-5">
                <TerminalIcon />
              </IconTile>
              <CardTitle className="mt-2 text-lg">Local-first stack</CardTitle>
              <CardDescription>
                Next.js talks to a FastAPI service. Keras 3 runs the model on
                PyTorch, so TensorFlow is optional.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="rounded-lg border border-border/60 bg-background/60 p-2.5 font-mono text-[10px] leading-relaxed text-muted-foreground">
                <p>
                  <span className="text-primary">$</span> uvicorn api.main:app
                </p>
                <p>
                  <span className="text-primary">$</span> npm run dev
                </p>
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="mt-6 flex items-center justify-center gap-2 text-xs text-muted-foreground">
          <SparklesIcon className="size-3.5 text-primary" />
          Built with shadcn/ui on Base UI, the ReUI and Magic UI registries.
        </div>
      </div>
    </section>
  );
}
