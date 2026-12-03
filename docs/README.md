# EcoLens documentation

Everything you need to run, understand, and deploy the project. Start here.

## If you only have five minutes

```powershell
# Terminal 1 — model API
python -m pip install -r api/requirements.txt
python -m uvicorn api.main:app --reload --port 8000

# Terminal 2 — website
cd web
npm install
npm run dev
```

Open <http://localhost:3000>. API docs: <http://127.0.0.1:8000/docs>.

Or run both at once:

```powershell
.\run.ps1
```

## Documentation map

| Document | Read it when… |
| --- | --- |
| [`RUNBOOK.md`](RUNBOOK.md) | You want local commands, architecture, file map, environment variables, or troubleshooting |
| [`COMMANDS.md`](COMMANDS.md) | You want a copy-paste cheat sheet for local work, Docker, Hugging Face and Vercel |
| [`DEPLOYMENT.md`](DEPLOYMENT.md) | You want to put the site on Vercel and the model on Hugging Face Spaces |
| [`../api/README.md`](../api/README.md) | You need API endpoints, request/response examples, or backend configuration |
| [`../web/README.md`](../web/README.md) | You are working on the Next.js frontend |
| [`../README.md`](../README.md) | You want the project overview, model card, metrics and screenshots |
| [`../.opencode/skills/shadcn-cli/SKILL.md`](../.opencode/skills/shadcn-cli/SKILL.md) | You need the shadcn CLI / registry reference |

## What runs where

```text
Browser
  └─ Next.js website (web/)          http://localhost:3000
       └─ fetch NEXT_PUBLIC_API_URL
            └─ FastAPI (api/)        http://127.0.0.1:8000
                 └─ Keras 3 + PyTorch → final_model.h5
```

- The **website** is static-friendly Next.js, so it deploys to Vercel.
- The **model service** is a Python container, because the 94 MB model and the
  Keras/PyTorch runtime do not fit Vercel's serverless limits. It deploys to
  Hugging Face Spaces (recommended), Render, Fly.io, Modal, etc.
- If the API is unreachable, the website still works but clearly labels results
  as **Demo**.

## Current verification status

Verified locally on **3 December 2026**:

- `npm run build` — passed
- `npm run lint` — passed
- `npx tsc --noEmit` — passed
- `GET /api/health` — 200, model loaded, 9 classes
- `POST /api/predict` with `visualization/water_bottle.jpg` — Plastic ≈ 94.8%
- `POST /api/feedback` — 201, appended to `api/data/feedback.jsonl`
- Browser smoke test — classifier, feedback, command palette, theme toggle,
  camera dialog, mobile menu, no horizontal overflow, no console errors
- Production bundle (`next start`) — live model + command palette verified
- CORS preflight with a Vercel-style origin — 200 with
  `access-control-allow-origin`
- Docker image for Hugging Face Spaces — built (1.81 GB), health check passed,
  and a real prediction returned Plastic 94.8% in ~221 ms

Deployment itself was **not** performed from this machine because the Vercel
and Hugging Face CLIs are not logged in. [`DEPLOYMENT.md`](DEPLOYMENT.md) has the
complete step-by-step path. The only manual steps are authenticating your two
accounts and running the deploy commands.

## Interview demo checklist

1. Open the Vercel URL.
2. Go to **Classify**.
3. Click the **Water bottle** example.
4. Confirm the badge says **Live model** (not Demo).
5. Point out the nine-class distribution and the disposal card.
6. Try a webcam capture on your laptop.
7. Open **Insights** for the dataset/evaluation and **Model** for the training
   recipe and API surface.

If a Hugging Face Space has been idle, the first prediction may take 30–60
seconds while it wakes up. That is expected on the free CPU tier.
