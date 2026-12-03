"""Inference service for the RealWaste classifier.

The original project loaded TensorFlow/Keras 2.x. There is no need for a full
TensorFlow install at inference time: Keras 3 can load the same ``.h5`` weights
on the Torch backend. Set ``KERAS_BACKEND`` before importing Keras.
"""

from __future__ import annotations

import io
import os
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from PIL import Image, ImageOps

from .waste_data import CLASS_NAMES, MODEL

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "final_model.h5"
IMAGE_SIZE = (299, 299)


class ModelNotReadyError(RuntimeError):
    pass


class WasteClassifier:
    """Lazily loaded, thread-safe wrapper around the Keras model."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
        self._model: Any | None = None
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._loaded_at: float | None = None
        self._load_error: str | None = None

    # ------------------------------------------------------------------ state
    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def loaded_at(self) -> float | None:
        return self._loaded_at

    def load(self) -> None:
        """Load the model once. Safe to call from multiple threads."""
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            if not self.model_path.exists():
                self._load_error = f"Model file not found: {self.model_path}"
                raise ModelNotReadyError(self._load_error)
            try:
                import keras  # imported here so the API can boot without it

                started = time.perf_counter()
                model = keras.models.load_model(str(self.model_path), compile=False)
                self._loaded_at = time.time()
                self._model = model
                self._load_error = None
                print(
                    f"[model] loaded {self.model_path.name} in "
                    f"{time.perf_counter() - started:.2f}s "
                    f"({model.count_params():,} parameters)",
                    flush=True,
                )
            except Exception as exc:  # pragma: no cover - depends on environment
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise ModelNotReadyError(self._load_error) from exc

    # -------------------------------------------------------------- inference
    @staticmethod
    def preprocess(image: Image.Image) -> np.ndarray:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32) / 255.0
        return np.expand_dims(array, axis=0)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        if self._model is None:
            self.load()
        assert self._model is not None

        batch = self.preprocess(image)
        started = time.perf_counter()
        with self._lock:
            raw = self._model.predict(batch, verbose=0)
        elapsed_ms = (time.perf_counter() - started) * 1000

        probabilities = np.asarray(raw, dtype=np.float64).reshape(-1)
        if probabilities.size != len(CLASS_NAMES):
            raise RuntimeError(
                f"Model returned {probabilities.size} scores, expected {len(CLASS_NAMES)}"
            )

        ranked = sorted(
            (
                {"label": label, "probability": float(prob)}
                for label, prob in zip(CLASS_NAMES, probabilities)
            ),
            key=lambda item: item["probability"],
            reverse=True,
        )
        top = ranked[0]
        return {
            "predicted": top["label"],
            "confidence": top["probability"],
            "predictions": ranked,
            "latencyMs": round(elapsed_ms, 1),
            "model": {
                "name": MODEL["name"],
                "backbone": MODEL["backbone"],
                "framework": MODEL["framework"],
            },
        }


def read_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data))
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable image.") from exc


classifier = WasteClassifier()
