import type { Metadata } from "next";
import Link from "next/link";
import {
  ArrowRightIcon,
  BracesIcon,
  CheckIcon,
  CpuIcon,
  ExternalLinkIcon,
  GaugeIcon,
  LayersIcon,
  ScaleIcon,
  ShieldAlertIcon,
  TerminalIcon,
  TriangleAlertIcon,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import {
  Timeline,
  TimelineContent,
  TimelineDate,
  TimelineHeader,
  TimelineIndicator,
  TimelineItem,
  TimelineSeparator,
  TimelineTitle,
} from "@/components/reui/timeline";
import {
  Stepper,
  StepperContent,
  StepperIndicator,
  StepperItem,
  StepperNav,
  StepperPanel,
  StepperSeparator,
  StepperTitle,
  StepperTrigger,
} from "@/components/reui/stepper";
import { SectionHeading } from "@/components/site/section-heading";
import {
  METRICS,
  MODEL,
  PIPELINE,
  pct,
} from "@/lib/waste-data";

export const metadata: Metadata = {
  title: "Model card",
  description:
    "Architecture, training recipe, evaluation and limitations of the InceptionV3 transfer-learning waste classifier, plus a local API quickstart.",
};

const API_DOCS_URL = `${(
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000"
).replace(/\/$/, "")}/docs`;

const SPECS = [
  { label: "Backbone", value: MODEL.backbone, detail: MODEL.fineTuning },
  { label: "Head", value: MODEL.head, detail: "dropout regularised" },
  { label: "Input", value: MODEL.input, detail: "RGB, rescaled 1/255" },
  { label: "Parameters", value: "22,329,641", detail: "≈ 89.7 MB on disk" },
  { label: "Training", value: MODEL.training, detail: "class weights included" },
  { label: "Augmentation", value: MODEL.augmentation, detail: "training split only" },
];

const API_ROUTES = [
  { method: "GET", path: "/api/health", detail: "model readiness and class count" },
  { method: "GET", path: "/api/meta", detail: "dataset, model and metrics metadata" },
  { method: "POST", path: "/api/predict", detail: "multipart image → ranked softmax scores" },
  { method: "POST", path: "/api/feedback", detail: "opt-in correct / incorrect signal" },
];

const RUN_STEPS = [
  {
    title: "Install",
    description:
      "Create a Python environment with the API requirements. Keras 3 runs on PyTorch, so TensorFlow is not required for inference.",
    code: "python -m pip install -r api/requirements.txt\ncd web && npm install",
  },
  {
    title: "API",
    description:
      "Start FastAPI from the repository root. The model loads once and stays warm. Swagger is available at /docs.",
    code: "uvicorn api.main:app --reload --port 8000",
  },
  {
    title: "Web",
    description:
      "Start Next.js. The classifier calls NEXT_PUBLIC_API_URL, which defaults to 127.0.0.1:8000.",
    code: "cd web\nnpm run dev\n# open http://localhost:3000",
  },
];

const LIMITATIONS = [
  {
    icon: GaugeIcon,
    title: "Not calibrated",
    body: "Softmax scores rank the nine classes; they are not calibrated probabilities that the prediction is correct.",
  },
  {
    icon: ScaleIcon,
    title: "Imbalanced training data",
    body: "Plastic and Metal dominate the dataset. Class weights help, but rare-class recall stays fragile.",
  },
  {
    icon: ShieldAlertIcon,
    title: "Not a sorting actuator",
    body: "Do not wire this model directly to a sorting machine. Human review or a second sensor is required.",
  },
  {
    icon: TriangleAlertIcon,
    title: "Domain shift",
    body: "Studio photos, unusual lighting and packaging formats outside RealWaste can shift the distribution.",
  },
];

export default function ModelPage() {
  return (
    <div className="container-page py-10 sm:py-14">
      <div className="max-w-3xl">
        <Badge
          variant="outline"
          className="gap-1.5 rounded-full border-primary/25 bg-primary/5 text-primary"
        >
          <CpuIcon className="size-3.5" />
          Model card
        </Badge>
        <h1 className="mt-4 font-display text-4xl leading-[0.98] tracking-tight sm:text-5xl">
          InceptionV3, fine-tuned for{" "}
          <span className="italic text-primary">landfill reality.</span>
        </h1>
        <p className="mt-4 text-muted-foreground">
          A 22-million-parameter transfer-learning model with a deliberately
          small classification head. This page documents the training recipe,
          the evaluation, the API surface and the limits.
        </p>
        <div className="mt-5 flex flex-wrap gap-1.5">
          <Badge variant="outline">Keras 3 · Torch backend</Badge>
          <Badge variant="outline">89.7 MB</Badge>
          <Badge variant="outline">
            {pct(METRICS.test.accuracy, 0)} test accuracy
          </Badge>
          <Badge variant="outline">9 classes</Badge>
        </div>
      </div>

      <div className="mt-8 grid gap-4 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Architecture</CardTitle>
            <CardDescription>
              InceptionV3 provides the visual features; the head is intentionally
              compact.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            {[
              {
                name: "InceptionV3",
                detail: "ImageNet weights · last 5 layers unfrozen",
                tag: "20.3M frozen",
                tone: "bg-primary/10 text-primary",
              },
              {
                name: "GlobalAveragePooling2D",
                detail: "spatial maps → one vector",
                tag: "pooling",
                tone: "bg-chart-2/10 text-chart-2",
              },
              {
                name: "Dense · 256",
                detail: "ReLU activation",
                tag: "trainable",
                tone: "bg-chart-3/10 text-chart-3",
              },
              {
                name: "Dropout · 0.5",
                detail: "regularisation",
                tag: "50%",
                tone: "bg-chart-4/10 text-chart-4",
              },
              {
                name: "Dense · 9",
                detail: "softmax over the RealWaste classes",
                tag: "output",
                tone: "bg-chart-5/10 text-chart-5",
              },
            ].map((layer, index) => (
              <div key={layer.name}>
                <div className="flex items-center justify-between gap-3 rounded-xl border border-border/60 bg-muted/15 px-3.5 py-3">
                  <div className="flex items-center gap-3">
                    <span
                      className={`grid size-8 place-items-center rounded-lg font-mono text-[10px] font-semibold ${layer.tone}`}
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
                  <Badge variant="outline" className="text-[10px]">
                    {layer.tag}
                  </Badge>
                </div>
                {index < 4 ? (
                  <div className="mx-auto h-2 w-px bg-border" />
                ) : null}
              </div>
            ))}
          </CardContent>
        </Card>

        <div className="space-y-4">
          <Card size="sm">
            <CardHeader>
              <CardTitle>Evaluation</CardTitle>
              <CardDescription>Held-out test split</CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              {[
                { label: "Accuracy", value: pct(METRICS.test.accuracy, 0) },
                { label: "Macro F1", value: METRICS.test.macroF1.toFixed(2) },
                { label: "Weighted F1", value: METRICS.test.weightedF1.toFixed(2) },
                { label: "Train accuracy", value: pct(METRICS.train.accuracy, 0) },
              ].map((metric) => (
                <div
                  key={metric.label}
                  className="flex items-center justify-between text-xs"
                >
                  <span className="text-muted-foreground">{metric.label}</span>
                  <span className="font-mono font-medium">{metric.value}</span>
                </div>
              ))}
              <Separator />
              <p className="text-[10px] leading-relaxed text-muted-foreground">
                Macro average is the honest number here: it weights every class
                equally instead of letting Plastic dominate.
              </p>
            </CardContent>
          </Card>

          <Card size="sm">
            <CardHeader>
              <CardTitle>At a glance</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-muted-foreground">Framework</span>
                <span className="font-mono">{MODEL.framework}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-muted-foreground">Input</span>
                <span className="font-mono">{MODEL.input}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-muted-foreground">Size</span>
                <span className="font-mono">{MODEL.sizeMb} MB</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-muted-foreground">Classes</span>
                <span className="font-mono">9</span>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>

      <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {SPECS.map((spec) => (
          <Card key={spec.label} size="sm">
            <CardHeader>
              <CardDescription className="text-[10px] uppercase tracking-[0.16em]">
                {spec.label}
              </CardDescription>
            </CardHeader>
            <CardContent>
              <p className="text-sm font-medium">{spec.value}</p>
              <p className="mt-1 text-[10px] text-muted-foreground">
                {spec.detail}
              </p>
            </CardContent>
          </Card>
        ))}
      </div>

      <section id="pipeline" className="mt-16">
        <SectionHeading
          eyebrow="Training recipe"
          title={
            <>
              Six phases, one reproducible{" "}
              <span className="italic text-primary">pipeline.</span>
            </>
          }
          description="The notebook is still in the repository. This is the path it takes from raw folders to the deployed model."
        />

        <Timeline defaultValue={PIPELINE.length} className="mt-8">
          {PIPELINE.map((step, index) => (
            <TimelineItem key={step.title} step={index + 1}>
              <TimelineIndicator className="border-primary/40 bg-primary" />
              <TimelineSeparator />
              <TimelineHeader>
                <TimelineDate>Phase 0{index + 1}</TimelineDate>
                <TimelineTitle className="font-display text-lg">
                  {step.title}
                </TimelineTitle>
              </TimelineHeader>
              <TimelineContent>
                <p className="max-w-2xl leading-relaxed">{step.description}</p>
                <p className="mt-2 inline-block rounded-md border border-border/60 bg-muted/30 px-2 py-1 font-mono text-[10px] text-muted-foreground">
                  {step.detail}
                </p>
              </TimelineContent>
            </TimelineItem>
          ))}
        </Timeline>
      </section>

      <section className="mt-16 grid gap-4 lg:grid-cols-[1.1fr_0.9fr]">
        <Card>
          <CardHeader>
            <CardTitle>Run it locally</CardTitle>
            <CardDescription>
              Three commands from a clean checkout to a live classifier.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Stepper defaultValue={1} className="w-full">
              <StepperNav className="mb-5">
                {RUN_STEPS.map((step, index) => (
                  <StepperItem key={step.title} step={index + 1}>
                    <StepperTrigger className="gap-2">
                      <StepperIndicator>{index + 1}</StepperIndicator>
                      <StepperTitle className="hidden text-xs sm:block">
                        {step.title}
                      </StepperTitle>
                    </StepperTrigger>
                    {index < RUN_STEPS.length - 1 ? <StepperSeparator /> : null}
                  </StepperItem>
                ))}
              </StepperNav>
              <StepperPanel>
                {RUN_STEPS.map((step, index) => (
                  <StepperContent key={step.title} value={index + 1}>
                    <p className="text-sm leading-relaxed text-muted-foreground">
                      {step.description}
                    </p>
                    <pre className="mt-3 overflow-x-auto rounded-xl border border-border/60 bg-muted/30 p-3 font-mono text-[11px] leading-relaxed">
                      <code>{step.code}</code>
                    </pre>
                  </StepperContent>
                ))}
              </StepperPanel>
            </Stepper>
          </CardContent>
        </Card>

        <Card id="legacy">
          <CardHeader>
            <CardTitle>Legacy Streamlit app</CardTitle>
            <CardDescription>
              The original interface is still runnable from the repository root.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <p className="text-sm leading-relaxed text-muted-foreground">
              <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
                app.py
              </code>{" "}
              and its modules (
              <code className="font-mono text-xs">home.py</code>,{" "}
              <code className="font-mono text-xs">prediction.py</code>,{" "}
              <code className="font-mono text-xs">eda.py</code>) remain in
              place. The React site does not depend on Streamlit, but nothing was
              deleted.
            </p>
            <pre className="overflow-x-auto rounded-xl border border-border/60 bg-muted/30 p-3 font-mono text-[11px]">
              <code>streamlit run app.py</code>
            </pre>
            <Button variant="outline" size="sm" className="gap-1.5" nativeButton={false} render={<Link href="/classify" />}>
              Use the new classifier
              <ArrowRightIcon className="size-3.5" />
            </Button>
          </CardContent>
        </Card>
      </section>

      <section className="mt-16 grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between gap-3">
              <div>
                <CardTitle>API surface</CardTitle>
                <CardDescription>
                  Four endpoints, JSON in and out.
                </CardDescription>
              </div>
              <Badge variant="outline" className="gap-1">
                <BracesIcon className="size-3" />
                FastAPI
              </Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-2">
            {API_ROUTES.map((route) => (
              <div
                key={route.path}
                className="flex flex-col gap-1 rounded-lg border border-border/60 bg-muted/15 px-3 py-2 sm:flex-row sm:items-center sm:gap-3"
              >
                <Badge
                  variant={route.method === "GET" ? "secondary" : "default"}
                  className="w-fit font-mono text-[10px]"
                >
                  {route.method}
                </Badge>
                <code className="font-mono text-xs">{route.path}</code>
                <span className="text-[10px] text-muted-foreground sm:ml-auto">
                  {route.detail}
                </span>
              </div>
            ))}
            <pre className="mt-3 overflow-x-auto rounded-xl border border-border/60 bg-muted/30 p-3 font-mono text-[10px] leading-relaxed">
              <code>{`curl -X POST http://127.0.0.1:8000/api/predict \\
  -F "file=@bottle.jpg;type=image/jpeg"`}</code>
            </pre>
            <a
              href={API_DOCS_URL}
              target="_blank"
              rel="noreferrer"
              className="mt-2 inline-flex items-center gap-1.5 text-xs font-medium text-primary underline-offset-4 hover:underline"
            >
              Open Swagger UI
              <ExternalLinkIcon className="size-3.5" />
            </a>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Limits and responsible use</CardTitle>
            <CardDescription>
              What this model should not be trusted to do.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {LIMITATIONS.map((item) => (
              <div key={item.title} className="flex gap-3">
                <span className="mt-0.5 grid size-8 shrink-0 place-items-center rounded-lg bg-muted text-muted-foreground">
                  <item.icon className="size-4" />
                </span>
                <div>
                  <p className="text-xs font-medium">{item.title}</p>
                  <p className="mt-0.5 text-[11px] leading-relaxed text-muted-foreground">
                    {item.body}
                  </p>
                </div>
              </div>
            ))}
          </CardContent>
        </Card>
      </section>

      <section className="mt-16 rounded-2xl border border-border/70 bg-muted/15 p-6 sm:p-8">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-xl">
            <h2 className="font-display text-3xl tracking-tight">
              Built with a modern, source-owned stack
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
              Next.js 16 App Router, Tailwind CSS v4, shadcn/ui on Base UI,
              ReUI and Magic UI registries, FastAPI and Keras 3 on PyTorch.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            {[
              { icon: LayersIcon, label: "shadcn · Base UI" },
              { icon: TerminalIcon, label: "FastAPI" },
              { icon: CpuIcon, label: "Keras 3 · Torch" },
              { icon: CheckIcon, label: "ReUI registry" },
            ].map((item) => (
              <Badge key={item.label} variant="outline" className="gap-1.5 py-1">
                <item.icon className="size-3" />
                {item.label}
              </Badge>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
