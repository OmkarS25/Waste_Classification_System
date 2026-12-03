import { WASTE_STREAMS, type WasteStream } from "@/lib/waste-data";

export type PredictionItem = {
  label: string;
  probability: number;
};

export type PredictionResult = {
  requestId: string;
  predicted: string;
  confidence: number;
  predictions: PredictionItem[];
  latencyMs: number;
  createdAt: string;
  image: {
    name: string;
    width: number;
    height: number;
    bytes: number;
  };
  model: {
    name: string;
    backbone: string;
    framework: string;
  };
  source: "api" | "demo";
};

export const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000"
).replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  constructor(message: string, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function predictImage(
  file: File,
  signal?: AbortSignal,
): Promise<PredictionResult> {
  const form = new FormData();
  form.append("file", file);

  const response = await fetch(`${API_URL}/api/predict`, {
    method: "POST",
    body: form,
    signal,
  });

  if (!response.ok) {
    let message = `Prediction failed (${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) message = body.detail;
    } catch {
      // Keep the status-based message.
    }
    throw new ApiError(message, response.status);
  }

  const data = (await response.json()) as Omit<PredictionResult, "source">;
  return { ...data, source: "api" };
}

export async function checkHealth(signal?: AbortSignal): Promise<{
  ok: boolean;
  status: string;
}> {
  try {
    const response = await fetch(`${API_URL}/api/health`, {
      cache: "no-store",
      signal,
    });
    if (!response.ok) return { ok: false, status: "offline" };
    const data = (await response.json()) as { status: string };
    return { ok: data.status === "ok", status: data.status };
  } catch {
    return { ok: false, status: "offline" };
  }
}

export async function sendFeedback(payload: {
  predicted: string;
  actual: "correct" | "incorrect";
  confidence?: number;
  source?: string;
  notes?: string;
}): Promise<void> {
  const response = await fetch(`${API_URL}/api/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new ApiError("Feedback could not be saved.", response.status);
  }
}

/* ------------------------------------------------------------------ demo -- */

function hashString(value: string) {
  let hash = 2166136261;
  for (let i = 0; i < value.length; i += 1) {
    hash ^= value.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function demoPrediction(file: {
  name: string;
  size: number;
  width?: number;
  height?: number;
}, hint?: string): PredictionResult {
  const random = mulberry32(hashString(`${file.name}:${file.size}:${hint ?? ""}`));
  const hinted = hint ? WASTE_STREAMS.find((stream) => stream.label === hint) : undefined;

  const weights = WASTE_STREAMS.map((stream) => {
    const base = 0.01 + random() * 0.09;
    const boost =
      hinted && stream.label === hinted.label ? 0.85 + random() * 0.35 : 0;
    return { label: stream.label, probability: base + boost };
  });

  const total = weights.reduce((sum, item) => sum + item.probability, 0);
  const predictions = weights
    .map((item) => ({ ...item, probability: item.probability / total }))
    .sort((a, b) => b.probability - a.probability);

  return {
    requestId: `demo-${hashString(file.name).toString(16)}`,
    predicted: predictions[0].label,
    confidence: predictions[0].probability,
    predictions,
    latencyMs: 18 + Math.round(random() * 40),
    createdAt: new Date().toISOString(),
    image: {
      name: file.name,
      width: file.width ?? 1024,
      height: file.height ?? 768,
      bytes: file.size,
    },
    model: {
      name: "Demo distribution preview",
      backbone: "Seeded locally in the browser",
      framework: "No backend connection",
    },
    source: "demo",
  };
}

export function streamFor(label: string): WasteStream | undefined {
  return WASTE_STREAMS.find((stream) => stream.label === label);
}

export async function createThumbnail(file: File, size = 128): Promise<string> {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(size / bitmap.width, size / bitmap.height, 1);
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas is unavailable.");
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return canvas.toDataURL("image/jpeg", 0.72);
}
