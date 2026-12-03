"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { toast } from "sonner";
import {
  ArrowRightIcon,
  CheckIcon,
  CircleAlertIcon,
  CopyIcon,
  LightbulbIcon,
  RefreshCwIcon,
  ScanLineIcon,
  ShieldCheckIcon,
  ThumbsDownIcon,
  ThumbsUpIcon,
  Trash2Icon,
  TriangleAlertIcon,
  UploadCloudIcon,
  WifiOffIcon,
  ZapIcon,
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
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { Spinner } from "@/components/ui/spinner";
import { CameraDialog } from "@/components/classify/camera-dialog";
import { StreamIcon } from "@/components/site/stream-icon";
import { useFileUpload } from "@/hooks/use-file-upload";
import { useRecentPredictions } from "@/hooks/use-recent-predictions";
import {
  ApiError,
  API_URL,
  checkHealth,
  createThumbnail,
  demoPrediction,
  predictImage,
  sendFeedback,
  streamFor,
  type PredictionResult,
} from "@/lib/api";
import {
  BIN_TONES,
  QUICK_PICKS,
  WASTE_STREAMS,
  pct,
} from "@/lib/waste-data";
import { cn } from "@/lib/utils";

type Phase = "idle" | "predicting" | "ready" | "error";
type ApiState = "checking" | "online" | "offline";

async function prepareForUpload(file: File): Promise<File> {
  try {
    const bitmap = await createImageBitmap(file);
    const maxDim = 1800;
    const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
    const needsResize = scale < 1 || file.size > 2.5 * 1024 * 1024;

    if (!needsResize) {
      bitmap.close();
      return file;
    }

    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const context = canvas.getContext("2d");
    if (!context) {
      bitmap.close();
      return file;
    }
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.9),
    );
    if (!blob) return file;
    return new File([blob], file.name.replace(/\.[^.]+$/, "") + ".jpg", {
      type: "image/jpeg",
    });
  } catch {
    return file;
  }
}

export function Classifier() {
  const [phase, setPhase] = useState<Phase>("idle");
  const [apiState, setApiState] = useState<ApiState>("checking");
  const [preview, setPreview] = useState<string | null>(null);
  const [fileName, setFileName] = useState("");
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<"correct" | "incorrect" | null>(null);
  const [sampleLoading, setSampleLoading] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const previewRef = useRef<string | null>(null);
  const { items, add, clear } = useRecentPredictions();

  const [
    { isDragging, errors },
    {
      openFileDialog,
      getInputProps,
      handleDragEnter,
      handleDragLeave,
      handleDragOver,
      handleDrop,
      clearFiles,
    },
  ] = useFileUpload({
    maxFiles: 1,
    maxSize: 12 * 1024 * 1024,
    accept: "image/jpeg,image/png,image/webp",
    multiple: false,
    onFilesAdded: (files) => {
      const next = files[0]?.file;
      if (next instanceof File) void handleSelected(next);
    },
  });

  const refreshHealth = useCallback(async () => {
    setApiState("checking");
    const { ok } = await checkHealth();
    setApiState(ok ? "online" : "offline");
  }, []);

  useEffect(() => {
    let active = true;
    checkHealth().then(({ ok }) => {
      if (active) setApiState(ok ? "online" : "offline");
    });
    return () => {
      active = false;
      abortRef.current?.abort();
      if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    };
  }, []);

  const handleSelected = useCallback(
    async (file: File, sampleHint?: string) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      if (previewRef.current) URL.revokeObjectURL(previewRef.current);
      const objectUrl = URL.createObjectURL(file);
      previewRef.current = objectUrl;

      setPreview(objectUrl);
      setFileName(file.name);
      setResult(null);
      setError(null);
      setFeedback(null);
      setPhase("predicting");

      try {
        const prepared = await prepareForUpload(file);
        const timer = setTimeout(() => controller.abort(), 60_000);

        let prediction: PredictionResult;
        try {
          prediction = await predictImage(prepared, controller.signal);
          setApiState("online");
        } catch (err) {
          if (controller.signal.aborted) throw err;
          const status = err instanceof ApiError ? err.status : 0;
          const recoverable = status === 0 || status >= 500;
          if (!recoverable) throw err;

          setApiState("offline");
          const bitmap = await createImageBitmap(prepared).catch(() => null);
          prediction = demoPrediction(
            {
              name: prepared.name,
              size: prepared.size,
              width: bitmap?.width,
              height: bitmap?.height,
            },
            sampleHint,
          );
          bitmap?.close();
          toast.warning("Backend offline — showing a demo distribution", {
            description: "Run uvicorn api.main:app for real predictions.",
          });
        } finally {
          clearTimeout(timer);
        }

        setResult(prediction);
        setPhase("ready");

        if (prediction.source === "api") {
          toast.success(`${prediction.predicted} · ${pct(prediction.confidence)}`, {
            description: `Inferred in ${Math.round(prediction.latencyMs)} ms`,
          });
        }

        const thumbnail = await createThumbnail(prepared).catch(() => undefined);
        add({
          id: prediction.requestId,
          label: prediction.predicted,
          confidence: prediction.confidence,
          thumbnail,
          source: prediction.source,
        });
      } catch (err) {
        if (controller.signal.aborted) {
          setPhase("idle");
          return;
        }
        const message =
          err instanceof Error ? err.message : "Something went wrong.";
        setError(message);
        setPhase("error");
        toast.error("Could not classify this image", { description: message });
      }
    },
    [add],
  );

  const handleSample = async (src: string, expected: string) => {
    setSampleLoading(src);
    try {
      const response = await fetch(src);
      if (!response.ok) throw new Error("The sample image could not be loaded.");
      const blob = await response.blob();
      const file = new File([blob], src.split("/").pop() ?? "sample.jpg", {
        type: blob.type || "image/jpeg",
      });
      await handleSelected(file, expected);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "The sample could not be loaded.";
      toast.error(message);
    } finally {
      setSampleLoading(null);
    }
  };

  const bootstrapped = useRef(false);
  useEffect(() => {
    if (bootstrapped.current || typeof window === "undefined") return;
    bootstrapped.current = true;
    const slug = new URLSearchParams(window.location.search).get("sample");
    if (!slug) return;
    const stream = WASTE_STREAMS.find((item) => item.slug === slug);
    if (!stream) return;
    // Defer so the deep-link load does not set state synchronously in the
    // effect body; queueMicrotask also survives React StrictMode's double run.
    queueMicrotask(() => {
      void handleSample(stream.sample, stream.label);
    });
    // Run once for the incoming ?sample= deep link.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const reset = () => {
    abortRef.current?.abort();
    if (previewRef.current) {
      URL.revokeObjectURL(previewRef.current);
      previewRef.current = null;
    }
    clearFiles();
    setPreview(null);
    setFileName("");
    setResult(null);
    setError(null);
    setFeedback(null);
    setPhase("idle");
  };

  const copyResult = async () => {
    if (!result) return;
    const stream = streamFor(result.predicted);
    const text = `${result.predicted} · ${pct(result.confidence)} confidence${
      stream ? ` · ${stream.bin}` : ""
    }`;
    try {
      await navigator.clipboard.writeText(text);
      toast.success("Result copied to the clipboard");
    } catch {
      toast.error("The clipboard is not available in this browser");
    }
  };

  const submitFeedback = async (actual: "correct" | "incorrect") => {
    if (!result) return;
    setFeedback(actual);
    try {
      await sendFeedback({
        predicted: result.predicted,
        actual,
        confidence: result.confidence,
        source: result.source,
      });
      toast.success(
        actual === "correct"
          ? "Thanks — feedback saved."
          : "Thanks — this helps map the failure modes.",
      );
    } catch {
      toast.info("Feedback noted in this session.");
    }
  };

  const predictedStream = result ? streamFor(result.predicted) : undefined;

  return (
    <section className="container-page py-10 sm:py-14">
      <div className="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <Badge
            variant="outline"
            className="gap-1.5 rounded-full border-primary/25 bg-primary/5 text-primary"
          >
            <ScanLineIcon className="size-3.5" />
            Live classifier
          </Badge>
          <h1 className="mt-4 font-display text-4xl leading-[0.98] tracking-tight sm:text-5xl">
            What is in your{" "}
            <span className="italic text-primary">bin?</span>
          </h1>
          <p className="mt-3 max-w-xl text-muted-foreground">
            Upload a photo or pick a RealWaste sample. The model returns a
            ranked prediction, a confidence score and disposal guidance.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex items-center gap-2 rounded-full border border-border/70 bg-card px-3 py-1.5 text-xs text-muted-foreground">
            <span
              className={cn(
                "size-2 rounded-full",
                apiState === "online" && "bg-emerald-500",
                apiState === "offline" && "bg-amber-500",
                apiState === "checking" && "animate-pulse bg-muted-foreground",
              )}
            />
            {apiState === "online"
              ? "API online"
              : apiState === "offline"
                ? "Demo mode"
                : "Checking API"}
            <Button
              variant="ghost"
              size="icon-xs"
              onClick={refreshHealth}
              aria-label="Re-check the API"
              className="text-muted-foreground"
            >
              <RefreshCwIcon className="size-3" />
            </Button>
          </div>
        </div>
      </div>

      {apiState === "offline" ? (
        <Alert className="mt-6 border-amber-500/30 bg-amber-500/10">
          <WifiOffIcon />
          <AlertTitle>The FastAPI service is not reachable</AlertTitle>
          <AlertDescription>
            Predictions will use a locally seeded demo distribution. Start the
            real model with{" "}
            <code className="rounded bg-background/60 px-1 py-0.5 font-mono text-[11px]">
              uvicorn api.main:app --port 8000
            </code>{" "}
            and retry. Expected URL: {API_URL}
          </AlertDescription>
        </Alert>
      ) : null}

      <div className="mt-8 grid gap-6 lg:grid-cols-[0.9fr_1.1fr]">
        <div className="space-y-4">
          <Card className="overflow-hidden">
            <CardHeader className="flex-row items-center justify-between gap-3">
              <div>
                <CardTitle>Source image</CardTitle>
                <CardDescription>
                  One photo at a time · JPG, PNG or WebP
                </CardDescription>
              </div>
              {fileName ? (
                <Badge variant="outline" className="max-w-36 truncate font-mono text-[10px]">
                  {fileName}
                </Badge>
              ) : null}
            </CardHeader>
            <CardContent>
              <div
                className={cn(
                  "relative overflow-hidden rounded-xl border-2 border-dashed transition-colors",
                  isDragging
                    ? "border-primary bg-primary/5"
                    : "border-border/70 bg-muted/20",
                )}
                onDragEnter={handleDragEnter}
                onDragLeave={handleDragLeave}
                onDragOver={handleDragOver}
                onDrop={handleDrop}
              >
                <input {...getInputProps()} className="sr-only" />
                {preview ? (
                  <div className="relative aspect-[4/3] bg-muted">
                    <Image
                      src={preview}
                      alt="The waste image selected for classification"
                      fill
                      unoptimized
                      sizes="(max-width: 1024px) 100vw, 480px"
                      className="object-contain"
                    />
                    {phase === "predicting" ? (
                      <>
                        <div className="absolute inset-0 bg-black/25" />
                        <div className="pointer-events-none absolute inset-x-0 top-0 h-24 animate-scan bg-gradient-to-b from-transparent via-emerald-300/40 to-transparent">
                          <div className="absolute inset-x-8 bottom-0 h-px bg-emerald-300 shadow-[0_0_18px_2px] shadow-emerald-300/70" />
                        </div>
                        <span className="absolute left-3 top-3 inline-flex items-center gap-1.5 rounded-full bg-black/50 px-2.5 py-1 text-[10px] uppercase tracking-[0.16em] text-white backdrop-blur">
                          <Spinner className="size-3" />
                          Scanning
                        </span>
                      </>
                    ) : null}
                    <div className="absolute inset-x-3 bottom-3 flex flex-wrap gap-2">
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={openFileDialog}
                        className="gap-1.5"
                      >
                        <UploadCloudIcon className="size-3.5" />
                        Replace
                      </Button>
                      <CameraDialog onCapture={(file) => handleSelected(file)} />
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={reset}
                        className="ml-auto gap-1.5 bg-background/60 backdrop-blur hover:bg-background/80"
                      >
                        <Trash2Icon className="size-3.5" />
                        Clear
                      </Button>
                    </div>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={openFileDialog}
                    className="group flex w-full flex-col items-center gap-4 px-6 py-12 text-center"
                  >
                    <span className="relative grid size-14 place-items-center rounded-full bg-primary/10 text-primary">
                      <UploadCloudIcon className="size-6" />
                      <span className="absolute inset-0 animate-pulse-ring rounded-full border border-primary/30" />
                    </span>
                    <span>
                      <span className="block text-sm font-medium">
                        Drop a photo here
                      </span>
                      <span className="mt-1 block text-xs text-muted-foreground">
                        or click to browse · up to 12 MB
                      </span>
                    </span>
                  </button>
                )}
              </div>

              {errors.length > 0 ? (
                <Alert variant="destructive" className="mt-3">
                  <CircleAlertIcon />
                  <AlertTitle>That file cannot be used</AlertTitle>
                  <AlertDescription>
                    {errors.map((message) => (
                      <p key={message}>{message}</p>
                    ))}
                  </AlertDescription>
                </Alert>
              ) : null}

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-foreground">
                <span className="inline-flex items-center gap-1.5">
                  <ShieldCheckIcon className="size-3.5 text-primary" />
                  Images are processed in memory
                </span>
                {!preview ? (
                  <CameraDialog onCapture={(file) => handleSelected(file)} />
                ) : null}
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Try an example</CardTitle>
              <CardDescription>
                Six images from the RealWaste sample set.
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-3 gap-2">
                {QUICK_PICKS.map((pick) => (
                  <button
                    key={pick.src}
                    type="button"
                    onClick={() => handleSample(pick.src, pick.expected)}
                    disabled={Boolean(sampleLoading)}
                    className="group relative overflow-hidden rounded-lg border border-border/60 text-left transition hover:border-primary/40 disabled:opacity-70"
                  >
                    <Image
                      src={pick.src}
                      alt={pick.label}
                      width={180}
                      height={135}
                      sizes="120px"
                      className="aspect-[4/3] w-full object-cover transition-transform duration-500 group-hover:scale-105"
                    />
                    <span className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 to-transparent px-2 pb-1.5 pt-4 text-[10px] font-medium text-white">
                      {pick.label}
                    </span>
                    {sampleLoading === pick.src ? (
                      <span className="absolute inset-0 grid place-items-center bg-black/45">
                        <Spinner className="text-white" />
                      </span>
                    ) : null}
                  </button>
                ))}
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="flex-row items-center justify-between gap-3">
              <div>
                <CardTitle>Recent predictions</CardTitle>
                <CardDescription>Stored only in this browser.</CardDescription>
              </div>
              {items.length > 0 ? (
                <Button
                  variant="ghost"
                  size="icon-xs"
                  onClick={clear}
                  aria-label="Clear recent predictions"
                >
                  <Trash2Icon className="size-3.5" />
                </Button>
              ) : null}
            </CardHeader>
            <CardContent>
              {items.length === 0 ? (
                <p className="text-xs text-muted-foreground">
                  Your last six predictions will appear here.
                </p>
              ) : (
                <ul className="space-y-2">
                  {items.map((item) => (
                    <li
                      key={`${item.id}-${item.timestamp}`}
                      className="flex items-center gap-3 rounded-lg border border-border/50 bg-background/40 p-2"
                    >
                      {item.thumbnail ? (
                        <Image
                          src={item.thumbnail}
                          alt=""
                          width={40}
                          height={40}
                          unoptimized
                          className="size-10 rounded-md object-cover"
                        />
                      ) : (
                        <span className="grid size-10 place-items-center rounded-md bg-muted text-muted-foreground">
                          <ScanLineIcon className="size-4" />
                        </span>
                      )}
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-xs font-medium">
                          {item.label}
                        </p>
                        <p className="text-[10px] text-muted-foreground">
                          {pct(item.confidence)} ·{" "}
                          {new Date(item.timestamp).toLocaleTimeString([], {
                            hour: "2-digit",
                            minute: "2-digit",
                          })}
                        </p>
                      </div>
                      {item.source === "demo" ? (
                        <Badge variant="outline" className="text-[9px]">
                          demo
                        </Badge>
                      ) : null}
                    </li>
                  ))}
                </ul>
              )}
            </CardContent>
          </Card>
        </div>

        <div className="space-y-4">
          <Card className={cn("overflow-hidden", phase === "ready" && "ring-primary/20")}>
            <CardHeader className="flex-row items-start justify-between gap-3">
              <div>
                <CardTitle>Prediction</CardTitle>
                <CardDescription>
                  {result
                    ? `Request ${result.requestId.slice(0, 8)} · ${Math.round(result.latencyMs)} ms`
                    : "Waiting for an image"}
                </CardDescription>
              </div>
              {result ? (
                <Badge
                  variant={result.source === "api" ? "default" : "outline"}
                  className="gap-1"
                >
                  {result.source === "api" ? (
                    <ZapIcon className="size-3" />
                  ) : (
                    <WifiOffIcon className="size-3" />
                  )}
                  {result.source === "api" ? "Live model" : "Demo"}
                </Badge>
              ) : null}
            </CardHeader>
            <CardContent>
              {phase === "idle" ? <IdleResult /> : null}
              {phase === "predicting" ? <PredictingResult /> : null}
              {phase === "error" ? (
                <Alert variant="destructive">
                  <CircleAlertIcon />
                  <AlertTitle>This image could not be classified</AlertTitle>
                  <AlertDescription>
                    {error ?? "Try another image."}
                  </AlertDescription>
                </Alert>
              ) : null}
              {phase === "ready" && result && predictedStream ? (
                <ResultBody
                  result={result}
                  stream={predictedStream}
                  feedback={feedback}
                  onFeedback={submitFeedback}
                  onCopy={copyResult}
                  onReset={reset}
                />
              ) : null}
            </CardContent>
          </Card>

          {phase === "ready" && predictedStream ? (
            <Card>
              <CardHeader className="flex-row items-start justify-between gap-3">
                <div>
                  <CardTitle>How to dispose of it</CardTitle>
                  <CardDescription>
                    Practical steps for {predictedStream.label.toLowerCase()}.
                  </CardDescription>
                </div>
                <Badge className={BIN_TONES[predictedStream.bin]}>
                  {predictedStream.bin}
                </Badge>
              </CardHeader>
              <CardContent className="space-y-4">
                <ol className="grid gap-2 sm:grid-cols-3">
                  {predictedStream.prep.map((step, index) => (
                    <li
                      key={step}
                      className="rounded-lg border border-border/60 bg-muted/25 p-3"
                    >
                      <span className="font-mono text-[10px] text-primary">
                        0{index + 1}
                      </span>
                      <p className="mt-1 text-xs leading-relaxed">{step}</p>
                    </li>
                  ))}
                </ol>
                <div className="flex gap-2 rounded-lg border border-primary/20 bg-primary/5 p-3">
                  <LightbulbIcon className="mt-0.5 size-4 shrink-0 text-primary" />
                  <p className="text-xs leading-relaxed text-muted-foreground">
                    {predictedStream.tip}
                  </p>
                </div>
                <Button
                  variant="outline"
                  size="sm"
                  className="gap-1.5"
                  nativeButton={false} render={<Link href={`/guide#${predictedStream.slug}`} />}
                >
                  Read the full disposal guide
                  <ArrowRightIcon className="size-3.5" />
                </Button>
              </CardContent>
            </Card>
          ) : null}
        </div>
      </div>
    </section>
  );
}

function IdleResult() {
  return (
    <Empty className="border border-dashed">
      <EmptyHeader>
        <EmptyMedia variant="icon">
          <ScanLineIcon />
        </EmptyMedia>
        <EmptyTitle>No image yet</EmptyTitle>
        <EmptyDescription>
          Drop a photo, open the camera, or choose one of the examples. The
          full nine-class distribution appears here.
        </EmptyDescription>
      </EmptyHeader>
      <EmptyContent>
        <div className="flex flex-wrap justify-center gap-1.5 text-[10px] text-muted-foreground">
          <Badge variant="outline">299 × 299 input</Badge>
          <Badge variant="outline">softmax · 9 classes</Badge>
          <Badge variant="outline">~200 ms</Badge>
        </div>
      </EmptyContent>
    </Empty>
  );
}

function PredictingResult() {
  return (
    <div className="space-y-5">
      <div className="flex items-center gap-3">
        <Spinner className="size-5 text-primary" />
        <div>
          <p className="text-sm font-medium">Running inference…</p>
          <p className="text-xs text-muted-foreground">
            Resizing to 299×299, then a forward pass.
          </p>
        </div>
      </div>
      <div className="flex items-center gap-4">
        <Skeleton className="size-14 rounded-2xl" />
        <div className="space-y-2">
          <Skeleton className="h-6 w-32" />
          <Skeleton className="h-3 w-20" />
        </div>
        <Skeleton className="ml-auto size-20 rounded-full" />
      </div>
      <div className="space-y-2">
        {Array.from({ length: 5 }).map((_, index) => (
          <Skeleton key={index} className="h-4 w-full" />
        ))}
      </div>
    </div>
  );
}

function ResultBody({
  result,
  stream,
  feedback,
  onFeedback,
  onCopy,
  onReset,
}: {
  result: PredictionResult;
  stream: NonNullable<ReturnType<typeof streamFor>>;
  feedback: "correct" | "incorrect" | null;
  onFeedback: (value: "correct" | "incorrect") => void;
  onCopy: () => void;
  onReset: () => void;
}) {
  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-5 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-4">
          <span
            className={cn(
              "grid size-14 place-items-center rounded-2xl",
              stream.tint,
            )}
          >
            <StreamIcon icon={stream.icon} className="size-7" />
          </span>
          <div>
            <p className="text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
              Most likely
            </p>
            <h2 className="font-display text-3xl leading-none">
              {result.predicted}
            </h2>
            <Badge className={cn("mt-2", BIN_TONES[stream.bin])}>
              {stream.bin}
            </Badge>
          </div>
        </div>
        <ConfidenceRing value={result.confidence} />
      </div>

      {result.confidence < 0.6 ? (
        <Alert className="border-amber-500/30 bg-amber-500/10">
          <TriangleAlertIcon />
          <AlertTitle>Low confidence</AlertTitle>
          <AlertDescription>
            The top score is below 60%. Compare the alternatives before acting
            on this prediction.
          </AlertDescription>
        </Alert>
      ) : null}

      <Separator />

      <div>
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-medium">All nine scores</h3>
          <span className="text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
            softmax distribution
          </span>
        </div>
        <div className="space-y-2">
          {result.predictions.map((item, index) => {
            const itemStream = streamFor(item.label);
            return (
              <div
                key={item.label}
                className={cn(
                  "flex items-center gap-3 rounded-lg py-0.5",
                  index === 0 && "bg-primary/5 px-1",
                )}
              >
                <span className="w-3 font-mono text-[10px] text-muted-foreground">
                  {index + 1}
                </span>
                <span
                  className={cn(
                    "grid size-6 shrink-0 place-items-center rounded-md",
                    itemStream
                      ? itemStream.tint
                      : "bg-muted text-muted-foreground",
                  )}
                >
                  {itemStream ? (
                    <StreamIcon icon={itemStream.icon} className="size-3" />
                  ) : (
                    <CircleAlertIcon className="size-3" />
                  )}
                </span>
                <span className="w-28 shrink-0 truncate text-xs">
                  {item.label}
                </span>
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                  <div
                    className="h-full rounded-full transition-[width] duration-700"
                    style={{
                      width: `${Math.max(item.probability * 100, 0.6)}%`,
                      backgroundColor: itemStream?.color ?? "var(--primary)",
                    }}
                  />
                </div>
                <span className="w-12 text-right font-mono text-[10px] tabular-nums text-muted-foreground">
                  {pct(item.probability, 1)}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <Separator />

      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="text-sm font-medium">Was this right?</p>
          <p className="text-xs text-muted-foreground">
            Feedback helps map the failure modes.
          </p>
        </div>
        <div className="flex gap-2">
          <Button
            size="sm"
            variant={feedback === "correct" ? "default" : "outline"}
            onClick={() => onFeedback("correct")}
            disabled={Boolean(feedback)}
            className="gap-1.5"
          >
            {feedback === "correct" ? (
              <CheckIcon className="size-3.5" />
            ) : (
              <ThumbsUpIcon className="size-3.5" />
            )}
            Looks right
          </Button>
          <Button
            size="sm"
            variant={feedback === "incorrect" ? "destructive" : "outline"}
            onClick={() => onFeedback("incorrect")}
            disabled={Boolean(feedback)}
            className="gap-1.5"
          >
            <ThumbsDownIcon className="size-3.5" />
            Not quite
          </Button>
        </div>
      </div>

      <div className="flex flex-wrap gap-2">
        <Button
          variant="outline"
          size="sm"
          onClick={onCopy}
          className="gap-1.5"
        >
          <CopyIcon className="size-3.5" />
          Copy result
        </Button>
        <Button variant="ghost" size="sm" onClick={onReset} className="gap-1.5">
          <RefreshCwIcon className="size-3.5" />
          New image
        </Button>
      </div>
    </div>
  );
}

function ConfidenceRing({ value }: { value: number }) {
  const degrees = Math.max(0, Math.min(360, Math.round(value * 360)));
  return (
    <div
      className="relative grid size-24 shrink-0 place-items-center rounded-full"
      style={{
        background: `conic-gradient(var(--primary) ${degrees}deg, color-mix(in oklch, var(--foreground) 8%, transparent) 0deg)`,
      }}
      role="img"
      aria-label={`Confidence ${pct(value)}`}
    >
      <div className="grid size-[5.4rem] place-items-center rounded-full bg-card text-center">
        <div>
          <p className="font-display text-2xl leading-none">{pct(value, 0)}</p>
          <p className="mt-1 text-[9px] uppercase tracking-[0.16em] text-muted-foreground">
            confidence
          </p>
        </div>
      </div>
    </div>
  );
}
