---
title: EcoLens Waste Classifier API
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
short_description: RealWaste classifier inference API
---

# EcoLens API

FastAPI inference service for the RealWaste waste classifier. It loads the
original `final_model.h5` through **Keras 3 on the PyTorch backend**, so a full
TensorFlow install is not required.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Model readiness |
| `GET` | `/api/meta` | Dataset, model and metrics metadata |
| `POST` | `/api/predict` | Multipart image → ranked softmax scores |
| `POST` | `/api/feedback` | Opt-in correct/incorrect signal |
| `GET` | `/api/feedback` | Aggregate feedback counts |
| `GET` | `/samples/*` | Original `visualization/` sample images |

Interactive docs are available at `/docs`.

## Space settings

Add these under **Settings → Variables and secrets** after creating the Space:

| Variable | Example | Purpose |
| --- | --- | --- |
| `ALLOWED_ORIGINS` | `https://your-app.vercel.app` | Exact frontend origin(s) |
| `ALLOWED_ORIGIN_REGEX` | `https://.*\.vercel\.app` | Allow all Vercel preview URLs |
| `EAGER_LOAD` | `1` | Warm the model at container startup |

Localhost origins are allowed by default, so the Space also works from
`http://localhost:3000`.

## Test the Space

```bash
curl https://<space-subdomain>.hf.space/api/health
curl -X POST https://<space-subdomain>.hf.space/api/predict \
  -F "file=@water_bottle.jpg;type=image/jpeg"
```

The first request after a period of inactivity may take 30–60 seconds while the
Space wakes up. The free CPU tier is intended for demos and interviews, not for
production traffic.
