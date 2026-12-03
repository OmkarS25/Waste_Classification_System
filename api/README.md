# EcoLens API

FastAPI service that loads `final_model.h5` and exposes the RealWaste
classifier to the Next.js site.

## Why Keras 3 + Torch?

The original Streamlit app depended on a TensorFlow/Keras 2 environment. Keras 3
can load the same `.h5` weights on the PyTorch backend, which makes the inference
service much lighter and avoids shipping a second deep-learning runtime. The
dataset and training notebook are unchanged.

## Run

From the repository root:

```bash
python -m pip install -r api/requirements.txt
uvicorn api.main:app --reload --port 8000
```

- Swagger UI: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/api/health
- Metadata: http://127.0.0.1:8000/api/meta

The model is loaded at startup by default. Set `EAGER_LOAD=0` to load lazily on
the first prediction.

## Endpoints

| Method | Path            | Description                                      |
| ------ | --------------- | ------------------------------------------------ |
| GET    | `/api/health`   | Model readiness, class count and load error      |
| GET    | `/api/meta`     | Dataset, model and evaluation metadata           |
| POST   | `/api/predict`  | Multipart image → ranked softmax scores          |
| POST   | `/api/feedback` | Opt-in correct / incorrect signal, appended JSONL |
| GET    | `/api/feedback` | Aggregate feedback counts                        |
| GET    | `/samples/*`    | The original `visualization/` sample images      |

## Prediction example

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -F "file=@visualization/water_bottle.jpg;type=image/jpeg"
```

```json
{
  "requestId": "0bfa66e2a5894788a845ffe8970463c5",
  "predicted": "Plastic",
  "confidence": 0.9476,
  "predictions": [
    { "label": "Plastic", "probability": 0.9476 },
    { "label": "Glass", "probability": 0.0367 }
  ],
  "latencyMs": 615.3,
  "image": { "name": "water_bottle.jpg", "width": 4284, "height": 5712, "bytes": 8100116 },
  "model": {
    "name": "InceptionV3 transfer-learning classifier",
    "backbone": "InceptionV3 (ImageNet weights, last 5 layers fine-tuned)",
    "framework": "Keras 3 (Torch backend)"
  },
  "demo": false
}
```

## Configuration

| Variable          | Default              | Purpose                                      |
| ----------------- | -------------------- | -------------------------------------------- |
| `MODEL_PATH`      | `final_model.h5`     | Override the model file location             |
| `EAGER_LOAD`      | `1`                  | Load the model during application startup    |
| `ALLOWED_ORIGINS` | (empty)              | Extra comma-separated CORS origins           |
| `ALLOWED_ORIGIN_REGEX` | localhost regex | Regex for CORS origins, e.g. Vercel previews |

Localhost origins are always allowed through the default regex. Add your deployed
frontend origin to `ALLOWED_ORIGINS` in production. For Vercel preview URLs, set
`ALLOWED_ORIGIN_REGEX=https://.*\.vercel\.app`.

The deployable Docker image and Hugging Face Space instructions are in
[`../deploy/hf-space/README.md`](../deploy/hf-space/README.md) and
[`../docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md).

## Privacy

Uploaded images are decoded in memory, resized and classified. They are never
written to disk. The optional feedback endpoint appends a JSON line to
`api/data/feedback.jsonl`, which is git-ignored.
