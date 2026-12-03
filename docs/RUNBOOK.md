# EcoLens runbook

Local development, commands, architecture, and troubleshooting.

---

## 1. Prerequisites

| Tool | Version | Check |
| --- | --- | --- |
| Python | 3.10–3.12 | `python --version` |
| Node.js | 20.9+ | `node --version` |
| npm | 10+ | `npm --version` |
| Docker | optional, for deployment testing | `docker --version` |

The model is served with **Keras 3 + PyTorch**. You do **not** need TensorFlow
for the API or website.

---

## 2. First-time setup

From the repository root:

```powershell
# Inference dependencies (FastAPI, Keras, PyTorch, Pillow)
python -m pip install -r api/requirements.txt

# Frontend dependencies
cd web
npm install
cd ..
```

Optional frontend environment file:

```powershell
Copy-Item web\.env.example web\.env.local
```

Default values are already correct for local development:

```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
NEXT_PUBLIC_SITE_URL=http://localhost:3000
```

---

## 3. Start everything

### Option A — one command (Windows)

```powershell
.\run.ps1
```

This opens the API and website in two PowerShell windows.

### Option B — two terminals

Terminal 1, from the repository root:

```powershell
python -m uvicorn api.main:app --reload --port 8000
```

Terminal 2:

```powershell
cd web
npm run dev
```

### URLs

| Service | URL |
| --- | --- |
| Website | <http://localhost:3000> |
| API | <http://127.0.0.1:8000> |
| Swagger | <http://127.0.0.1:8000/docs> |
| Health | <http://127.0.0.1:8000/api/health> |

---

## 4. Command reference

### Local development

```powershell
# API
python -m uvicorn api.main:app --reload --port 8000
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000   # accessible on LAN

# Web
cd web
npm run dev
npm run dev -- -p 3001                                      # different port
```

### Quality checks

```powershell
cd web
npm run lint
npx tsc --noEmit
npm run build
npm run start                                               # serve production build
```

### API checks

```powershell
# Health
curl.exe http://127.0.0.1:8000/api/health

# Metadata
curl.exe http://127.0.0.1:8000/api/meta

# Real prediction
curl.exe -X POST http://127.0.0.1:8000/api/predict `
  -F "file=@visualization/water_bottle.jpg;type=image/jpeg"

# Feedback
curl.exe -X POST http://127.0.0.1:8000/api/feedback `
  -H "Content-Type: application/json" `
  -d '{"predicted":"Plastic","actual":"correct","confidence":0.95}'

# Feedback summary
curl.exe http://127.0.0.1:8000/api/feedback
```

### Model-only check (no server)

```powershell
$env:KERAS_BACKEND = "torch"
python -c @"
import keras, numpy as np
from PIL import Image
m = keras.models.load_model('./final_model.h5', compile=False)
img = Image.open('visualization/water_bottle.jpg').convert('RGB').resize((299, 299))
arr = np.expand_dims(np.array(img) / 255.0, 0).astype('float32')
p = m.predict(arr, verbose=0)[0]
print(sorted(zip(
  ['Cardboard','Food Organics','Glass','Metal','Miscellaneous Trash','Paper','Plastic','Textile Trash','Vegetation'],
  p
), key=lambda x: -x[1])[:3])
"@
```

### Test the deployment container

This validates the exact image that will run on Hugging Face:

```powershell
.\deploy\hf-space\prepare.ps1
cd deploy\hf-space\space
docker build -t ecolens-api:test .
docker run --rm -p 8011:8000 ecolens-api:test
```

In another terminal:

```powershell
curl.exe http://127.0.0.1:8011/api/health
curl.exe -X POST http://127.0.0.1:8011/api/predict `
  -F "file=@..\..\..\visualization\water_bottle.jpg;type=image/jpeg"
```

Use another port if `8011` is occupied. The image is large (about 1.8 GB)
because it contains CPU PyTorch, Keras and the 94 MB model.

### Git

```powershell
git status
git add .
git commit -m "Build EcoLens React site and deployment setup"
git push origin main
```

---

## 5. Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│ Browser — Next.js 16 App Router (web/)                      │
│                                                             │
│  /            landing + scan preview                        │
│  /classify    upload · camera · results · feedback          │
│  /insights    dataset charts · evaluation · gallery         │
│  /model       model card · pipeline · quickstart · API      │
│  /guide       searchable disposal guide                     │
└───────────────────────────┬─────────────────────────────────┘
                            │ fetch NEXT_PUBLIC_API_URL
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ FastAPI (api/)                                              │
│                                                             │
│  POST /api/predict  → Keras 3 (Torch) → final_model.h5      │
│  GET  /api/health   → readiness                             │
│  GET  /api/meta     → dataset + model + metrics             │
│  POST /api/feedback → opt-in JSONL                          │
│  GET  /samples/*    → visualization/                        │
└─────────────────────────────────────────────────────────────┘
```

The model is loaded once at startup. Uploaded images are decoded in memory,
resized to 299×299, rescaled to `[0, 1]`, and classified. They are not written to
disk. The only optional persistence is `api/data/feedback.jsonl`.

---

## 6. Environment variables

### Frontend (`web/.env.local`)

| Variable | Default | Notes |
| --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000` | Baked into the client at **build time**. Redeploy after changing. |
| `NEXT_PUBLIC_SITE_URL` | `http://localhost:3000` | Used for metadata / Open Graph resolution |

### API

| Variable | Default | Notes |
| --- | --- | --- |
| `MODEL_PATH` | `<repo>/final_model.h5` | Override model location |
| `EAGER_LOAD` | `1` | Load model during startup; set `0` for lazy loading |
| `ALLOWED_ORIGINS` | empty | Comma-separated exact origins, e.g. `https://ecolens.vercel.app` |
| `ALLOWED_ORIGIN_REGEX` | localhost regex | Regex for preview origins, e.g. `https://.*\.vercel\.app` |
| `PORT` | `8000` | Docker/FastAPI port |

Localhost origins are always allowed by the default regex.

---

## 7. Project map

```text
api/
  main.py               FastAPI routes, CORS, feedback
  model_service.py      Keras 3 loader, preprocessing, inference
  waste_data.py         class names, dataset, metrics
  requirements.txt      pinned inference dependencies
  README.md             API reference

web/
  src/app/              routes and metadata
  src/components/       UI, landing, classify, insights, guide
  src/components/ui/    shadcn/ui on Base UI
  src/components/reui/  ReUI primitives
  src/lib/api.ts        inference client + demo fallback
  src/lib/waste-data.ts classes, counts, metrics, guide copy
  components.json       shadcn config + registry map
  vercel.json           explicit Vercel framework config
  .env.example          frontend env template

deploy/hf-space/
  Dockerfile            CPU-only PyTorch + FastAPI image
  README.md             Hugging Face Space metadata
  prepare.ps1           builds a standalone `space/` folder
  space/                generated, git-ignored

docs/
  README.md             documentation index
  RUNBOOK.md            this file
  DEPLOYMENT.md         Vercel + Hugging Face deployment
  preview-*.webp        screenshots
```

---

## 8. Common tasks

### Change the model

Replace `final_model.h5` at the repository root. Keep the output order the same
(9 classes, alphabetical as in `api/waste_data.py`). Restart the API. If you
deploy to Hugging Face, re-run `prepare.ps1` and upload the new model.

### Add a class

1. Update `CLASS_NAMES` and counts in `api/waste_data.py`.
2. Update `WASTE_STREAMS`, metrics and guide copy in
   `web/src/lib/waste-data.ts`.
3. Retrain/replace the model so its output layer matches.
4. Update the model card numbers in `web/src/app/model/page.tsx` if needed.

### Reset prediction history

The history lives in the browser's `localStorage` under
`ecolens:recent-predictions`. Use the trash button in **Recent predictions**, or
clear site data.

### Clear feedback

```powershell
Remove-Item api\data\feedback.jsonl -ErrorAction SilentlyContinue
```

### Change the theme / design tokens

Edit the `:root` and `.dark` blocks in `web/src/app/globals.css`.

### Add a shadcn component

```powershell
cd web
npx shadcn@latest add <component>
npx shadcn@latest add @reui/<item>
npx shadcn@latest add @magicui/<item>
```

See the local skill at `.opencode/skills/shadcn-cli/SKILL.md`.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| **Demo mode** badge on `/classify` | API not running or `NEXT_PUBLIC_API_URL` wrong | Start uvicorn; check `curl http://127.0.0.1:8000/api/health`; restart `npm run dev` after env changes |
| `ModuleNotFoundError: tensorflow` when importing Keras | `KERAS_BACKEND` not set | The API sets it in `model_service.py`; for manual scripts run `$env:KERAS_BACKEND="torch"` |
| `Address already in use` | Port 3000/8000 in use | Use `--port 3001` or stop the other process |
| `No module named 'multipart'` | FastAPI upload dependency missing | `python -m pip install python-multipart` |
| CORS error in the browser | Frontend origin not allowed | Add it to `ALLOWED_ORIGINS` on the API host, or use `ALLOWED_ORIGIN_REGEX` |
| 413 on upload | Image over 12 MB | The browser resizes large images, but the API also caps at 12 MB |
| Camera dialog shows permission error | Browser blocked camera or no device | Use `localhost`, allow camera permission, or upload a file |
| First Vercel prediction is slow | Hugging Face Space was asleep | Wait 30–60s; the free tier sleeps after inactivity |
| Changed `NEXT_PUBLIC_API_URL` but Vercel still uses the old one | `NEXT_PUBLIC_*` is baked at build time | Redeploy after changing the variable |
| `/samples` 404 on API | `visualization/` missing from container | Re-run `prepare.ps1` and include `visualization/` |
| Model not found in Docker | `final_model.h5` missing from Space repo | Re-run `prepare.ps1` and upload again |

### Logs

```powershell
# API request log: the terminal running uvicorn

# Vercel runtime/build logs
npx vercel logs <deployment-url>
# or Dashboard → Project → Deployments → Logs

# Hugging Face Space logs
# Space page → Logs tab
```

---

## 10. Privacy and limitations

- Uploaded images are processed in memory and not stored.
- Feedback is opt-in and appended to `api/data/feedback.jsonl` on the API host.
- The classifier is a research/demo model: 82% held-out accuracy, 0.82 macro F1.
- Softmax scores are not calibrated probabilities.
- Do not connect it to an automated sorting actuator without human review.
