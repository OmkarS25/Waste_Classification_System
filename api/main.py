"""FastAPI backend for the EcoLens waste-classification website.

Run from the repository root::

    uvicorn api.main:app --reload --port 8000

The Next.js app talks to this service through ``NEXT_PUBLIC_API_URL`` (defaults
to ``http://127.0.0.1:8000``).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .model_service import ModelNotReadyError, classifier, read_image
from .waste_data import CLASS_NAMES, DATASET, METRICS, MODEL

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "visualization"
FEEDBACK_DIR = Path(__file__).resolve().parent / "data"
FEEDBACK_FILE = FEEDBACK_DIR / "feedback.jsonl"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Warm the model up so the first upload is not punished by a cold start.
    if os.getenv("EAGER_LOAD", "1") == "1":
        try:
            classifier.load()
        except ModelNotReadyError as exc:
            print(f"[model] not ready at startup: {exc}", flush=True)
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="EcoLens Waste Classification API",
    version="2.0.0",
    description="InceptionV3 transfer-learning classifier for the RealWaste dataset.",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
]

origin_regex = os.getenv(
    "ALLOWED_ORIGIN_REGEX",
    r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")


class PredictionItem(BaseModel):
    label: str
    probability: float


class PredictionResponse(BaseModel):
    requestId: str
    predicted: str
    confidence: float
    predictions: list[PredictionItem]
    latencyMs: float
    createdAt: str
    image: dict[str, int | str]
    model: dict[str, str]
    demo: bool = False


class FeedbackRequest(BaseModel):
    predicted: str
    actual: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    source: str | None = Field(default=None, max_length=64)
    notes: str | None = Field(default=None, max_length=2000)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok" if classifier.ready else "warming",
        "modelLoaded": classifier.ready,
        "loadError": classifier.load_error,
        "loadedAt": classifier.loaded_at,
        "classes": len(CLASS_NAMES),
    }


@app.get("/api/meta")
def meta() -> dict:
    return {
        "dataset": DATASET,
        "model": MODEL,
        "metrics": METRICS,
        "classes": CLASS_NAMES,
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(
    file: Annotated[UploadFile, File(description="JPEG, PNG or WebP image")],
) -> PredictionResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Images must be smaller than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        image = read_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = classifier.predict(image)
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"The model is unavailable: {exc}",
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return PredictionResponse(
        requestId=uuid.uuid4().hex,
        createdAt=datetime.now(timezone.utc).isoformat(),
        image={
            "name": file.filename or "upload",
            "width": image.width,
            "height": image.height,
            "bytes": len(data),
        },
        **result,
    )


@app.post("/api/feedback", status_code=201)
def feedback(payload: FeedbackRequest) -> dict:
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **payload.model_dump(),
    }
    with FEEDBACK_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    return {"ok": True, "stored": str(FEEDBACK_FILE.name)}


@app.get("/api/feedback")
def feedback_summary() -> dict:
    if not FEEDBACK_FILE.exists():
        return {"total": 0, "correct": 0, "incorrect": 0}
    total = correct = incorrect = 0
    with FEEDBACK_FILE.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            try:
                actual = json.loads(line).get("actual")
            except json.JSONDecodeError:
                continue
            if actual == "correct":
                correct += 1
            elif actual == "incorrect":
                incorrect += 1
    return {"total": total, "correct": correct, "incorrect": incorrect}
