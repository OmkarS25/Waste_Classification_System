# ♻️ EcoLens — RealWaste waste classification

A production-style reimagining of the original Streamlit waste-classification
project. The model is unchanged; the experience is rebuilt as a fast, responsive
Next.js website backed by a small FastAPI inference service.

- **Frontend:** Next.js 16 (App Router) · Tailwind CSS v4 · TypeScript
- **UI system:** shadcn/ui on the **Base UI** behaviour engine
- **Registries:** [ReUI](https://reui.io) (`@reui`) and [Magic UI](https://magicui.design) (`@magicui`), installed with the shadcn CLI
- **Inference:** FastAPI · Keras 3 · PyTorch backend · the original `final_model.h5`
- **Dataset:** [RealWaste](https://github.com/OmkarS25/realwaste) — 4,752 landfill images, 9 material streams

![EcoLens home page](docs/preview-home.webp)

![EcoLens classifier](docs/preview-classify.webp)

---

## What changed

| Original Streamlit app | EcoLens |
| --- | --- |
| Single-page Streamlit radio navigation | Five routed pages with a shared layout, sticky header, mobile sheet and ⌘K command palette |
| Basic upload + bar chart | Drag-and-drop, webcam capture, sample deep links, confidence ring, low-confidence warning, feedback and local history |
| Static Plotly EDA | Recharts distribution, donut, per-class F1 and a full classification report |
| No model documentation | A model card with architecture, training timeline, interactive quickstart stepper and API reference |
| No disposal guidance | Searchable, filterable guide with nine preparation checklists and deep links |
| TensorFlow dependency for inference | Keras 3 + Torch backend — no TensorFlow required to serve predictions |
| Light-only default theme | Accessible light/dark theme with system preference support |

## Features

- **Live classifier** — drop an image, open the webcam, or pick a RealWaste
  sample. Returns all nine softmax scores, latency and the model metadata.
- **Honest uncertainty** — a prominent low-confidence warning below 60%, plus a
  full ranked distribution instead of only the winner.
- **Offline demo mode** — if the FastAPI service is unavailable, the UI clearly
  flags a locally seeded demo distribution instead of pretending it has a model.
- **Deep links** — `/classify?sample=plastic` launches a sample immediately;
  `/guide#glass` jumps to a stream; `/model#pipeline` opens the training recipe.
- **Dataset transparency** — class counts, imbalance ratio, stratified split,
  per-class precision/recall/F1 and a sample gallery.
- **Disposal guidance** — a bin, preparation checklist and practical tip for each
  of the nine streams.
- **Keyboard-first** — `⌘K` / `Ctrl K` opens the command palette.
- **Responsive + dark mode** — designed for 390 px phones through wide desktops.

## Screens

| Classifier | Dataset insights |
| --- | --- |
| ![Classifier](docs/preview-classify.webp) | ![Insights](docs/preview-insights.webp) |

| Model card | Disposal guide |
| --- | --- |
| ![Model card](docs/preview-model.webp) | ![Disposal guide](docs/preview-guide.webp) |

![Command palette](docs/preview-command-palette.webp)

![Dark mode](docs/preview-home-dark.webp)

## Quick start

Requirements: **Node.js 20.9+** and **Python 3.10–3.12**.

```bash
# 1. Install the inference dependencies
python -m pip install -r api/requirements.txt

# 2. Start the model API (from the repository root)
python -m uvicorn api.main:app --reload --port 8000

# 3. Start the website (in a second terminal)
cd web
npm install
npm run dev
```

Open <http://localhost:3000>. The API is documented at
<http://127.0.0.1:8000/docs>.

On Windows you can also run both processes from one command:

```powershell
.\run.ps1
```

To point the browser at a different API host, copy `web/.env.example` to
`web/.env.local` and edit `NEXT_PUBLIC_API_URL`.

## Deploy

The recommended production setup is:

- **Vercel** for the Next.js frontend
- **Hugging Face Spaces** (Docker) for the FastAPI + Keras model

The model is not deployed to Vercel itself: `final_model.h5` is 94 MB and the
CPU PyTorch/Keras runtime is around 1 GB, which exceeds serverless limits.
Hugging Face Spaces is built for model containers, and the frontend reaches it
over HTTPS.

Follow the complete command-by-command guide in
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). The local runbook, command reference
and troubleshooting live in [`docs/RUNBOOK.md`](docs/RUNBOOK.md), and
[`docs/COMMANDS.md`](docs/COMMANDS.md) is a copy-paste cheat sheet.

## Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│ Browser — Next.js 16 App Router                             │
│                                                             │
│  /            landing + live scan preview                   │
│  /classify    drag/drop · camera · results · feedback       │
│  /insights    dataset charts · evaluation table · gallery   │
│  /model       model card · pipeline · quickstart · API      │
│  /guide       searchable disposal guide                     │
│                                                             │
│  shadcn/ui (Base UI) · ReUI · Magic UI · Tailwind v4        │
└───────────────────────────┬─────────────────────────────────┘
                            │ fetch NEXT_PUBLIC_API_URL
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ FastAPI — api/main.py                                       │
│                                                             │
│  POST /api/predict   multipart → ranked softmax scores      │
│  GET  /api/health    model readiness                        │
│  GET  /api/meta      dataset + model + metrics              │
│  POST /api/feedback  opt-in JSONL feedback                  │
│  GET  /samples/*     original visualization images          │
│                                                             │
│  model_service.py → Keras 3 (Torch) → final_model.h5        │
└─────────────────────────────────────────────────────────────┘
```

The model is loaded once at API startup. Uploaded images are decoded in memory,
resized to 299×299, rescaled to `[0, 1]` and classified. They are not persisted.

## Model card

| Property | Value |
| --- | --- |
| Backbone | InceptionV3, ImageNet weights |
| Fine-tuning | All layers frozen except the last 5 |
| Head | `GlobalAveragePooling2D → Dense(256, ReLU) → Dropout(0.5) → Dense(9, softmax)` |
| Input | 299 × 299 × 3 |
| Parameters | 22,329,641 (≈ 89.7 MB) |
| Training | Adam · categorical cross-entropy · 50 epochs · early stopping · class weights |
| Augmentation | 90° rotation · 45° shear · horizontal flip · rescale 1/255 |
| Split | 80 / 10 / 10, stratified, `random_state=42` |
| Test accuracy | **82%** on 476 held-out images |
| Macro F1 | **0.82** |
| Weighted F1 | **0.82** |

### Per-class evaluation

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Cardboard | 75% | 87% | 81% | 46 |
| Food Organics | 88% | 68% | 77% | 41 |
| Glass | 75% | 95% | 84% | 42 |
| Metal | 85% | 86% | 86% | 79 |
| Miscellaneous Trash | 67% | 74% | 70% | 50 |
| Paper | 88% | 84% | 86% | 50 |
| Plastic | 93% | 67% | 78% | 92 |
| Textile Trash | 77% | 94% | 85% | 32 |
| Vegetation | 86% | 95% | 90% | 44 |
| **Macro average** | **81%** | **83%** | **82%** | **476** |

> A softmax score ranks the nine trained classes. It is **not** a calibrated
> probability that the prediction is correct, and this model is not suitable for
> driving an automated sorting actuator without human review.

### Dataset

| Class | Images |
| --- | ---: |
| Plastic | 921 |
| Metal | 790 |
| Paper | 500 |
| Miscellaneous Trash | 495 |
| Cardboard | 461 |
| Vegetation | 436 |
| Glass | 420 |
| Food Organics | 411 |
| Textile Trash | 318 |
| **Total** | **4,752** |

## API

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
    { "label": "Glass", "probability": 0.0367 },
    { "label": "Miscellaneous Trash", "probability": 0.0129 }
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

See [`api/README.md`](api/README.md) for configuration and privacy details.

## Project structure

```text
Waste_Classification_System/
├── api/                        FastAPI inference service
│   ├── main.py                 routes, CORS, feedback log
│   ├── model_service.py        Keras 3 loader + thread-safe inference
│   ├── waste_data.py           class names, dataset, metrics
│   ├── requirements.txt
│   └── README.md
├── web/                        Next.js website
│   ├── src/app/                routes: /, classify, insights, model, guide
│   ├── src/components/
│   │   ├── ui/                 shadcn components (Base UI)
│   │   ├── reui/               ReUI primitives (Base UI)
│   │   ├── landing/            landing sections
│   │   ├── classify/           upload, camera, result experience
│   │   ├── insights/           charts + gallery
│   │   └── guide/              searchable disposal guide
│   ├── src/lib/                API client, waste data, utilities
│   ├── src/hooks/              file upload + history hooks
│   ├── components.json         shadcn config + registry map
│   └── .env.example
├── .opencode/skills/shadcn-cli/  Local skill with the official CLI reference
├── deploy/hf-space/             Docker Space for the model API
├── docs/                        Runbook, deployment guide, screenshots
├── visualization/              sample images (also served by the API)
├── Dataset/                    RealWaste submodule
├── final_model.h5              trained InceptionV3 model
├── model_making.ipynb          training notebook
├── app.py ...                  legacy Streamlit app
├── run.ps1                     starts API + web on Windows
└── README.md
```

## Registries and the shadcn CLI

Components were discovered and installed with the shadcn CLI. The registry map
lives in [`web/components.json`](web/components.json):

```json
{
  "registries": {
    "@reui": "https://reui.io/r/{style}/{name}.json",
    "@aceternity": "https://ui.aceternity.com/registry/{name}.json",
    "@magicui": "https://magicui.design/r/{name}.json",
    "@kibo-ui": "https://kibo-ui.com/r/{name}.json"
  }
}
```

Examples:

```bash
cd web
npx shadcn@latest search @reui -q "file upload"
npx shadcn@latest add @reui/use-file-upload @reui/icon-tile @reui/timeline @reui/stepper
npx shadcn@latest add @magicui/marquee @magicui/number-ticker
```

The full CLI reference is stored as a local OpenCode skill at
[`.opencode/skills/shadcn-cli/SKILL.md`](.opencode/skills/shadcn-cli/SKILL.md).

## Legacy Streamlit app

The original interface and notebook are still present:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The React site does not import or depend on Streamlit.

## Limitations

- The model was trained on a single landfill dataset; lighting and packaging
  outside that distribution cause domain shift.
- Plastic and Metal dominate the class counts, so rare-class recall is fragile.
- Softmax scores are not calibrated probabilities.
- Images are processed locally by your own API; the optional feedback log is the
  only persisted data.
- This is an educational/research project, not a certified waste-sorting system.

## Credits

- Dataset: [RealWaste](https://github.com/OmkarS25/realwaste)
- UI foundations: [shadcn/ui](https://ui.shadcn.com), [Base UI](https://base-ui.com), [ReUI](https://reui.io), [Magic UI](https://magicui.design)
- Charts: [Recharts](https://recharts.org)
- Inference: [Keras 3](https://keras.io) on [PyTorch](https://pytorch.org), served with [FastAPI](https://fastapi.tiangolo.com)
