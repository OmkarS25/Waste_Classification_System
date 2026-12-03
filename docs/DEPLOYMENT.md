# Deploy EcoLens to Vercel + Hugging Face Spaces

This is the recommended production path:

```text
Vercel (Next.js website)
  └─ NEXT_PUBLIC_API_URL
       └─ Hugging Face Docker Space (FastAPI + Keras + PyTorch + final_model.h5)
```

Both services have free tiers that are suitable for an interview demo. The only
paid requirement is none; you need a free Vercel account and a free Hugging Face
account.

---

## Why the model is not running on Vercel

Vercel is excellent for the Next.js frontend, but it is not a good host for this
model:

- `final_model.h5` is **94 MB**.
- A CPU PyTorch + Keras runtime is roughly **1 GB installed**.
- Vercel serverless functions have strict bundle-size limits and short execution
  windows. They are designed for stateless web requests, not model hosting.
- Cold starts would be slow and the binary would need to be re-downloaded.

Hugging Face Spaces is built for exactly this: a Docker container with a model,
a persistent process, and a public HTTPS URL. The frontend stays on Vercel.

> If someone insists on a single Vercel project, the realistic options are
> converting the model to ONNX/TensorFlow.js (still a large download) or using a
> hosted inference provider. The split architecture is simpler, cheaper, and
> easier to explain in an interview.

---

## Prerequisites

1. A [Vercel account](https://vercel.com/signup) (Hobby is fine).
2. A [Hugging Face account](https://huggingface.co/join) (free).
3. The repository pushed to GitHub (already configured as `origin`).
4. Optional: Docker installed locally if you want to test the image before
   uploading.

> The exact Docker image used here has already been built and tested locally:
> `/api/health` returned 200, and a real prediction returned Plastic 94.8% in
> about 221 ms. The image is roughly 1.81 GB. You can repeat that test with the
> commands in [`RUNBOOK.md`](RUNBOOK.md#test-the-deployment-container).

Log in to the CLIs:

```powershell
npx vercel@latest login
huggingface-cli login
```

The commands below assume you are in the repository root unless stated
otherwise.

---

## Step 1 — Deploy the API to Hugging Face Spaces

### 1.1 Create the standalone Space folder

```powershell
.\deploy\hf-space\prepare.ps1
```

This creates `deploy/hf-space/space/` containing:

```text
space/
  api/
  final_model.h5
  visualization/
  Dockerfile
  README.md       # Hugging Face metadata
  .gitignore
```

The generated `space/` folder is git-ignored in the main repository.

### 1.2 Create the Space

```powershell
huggingface-cli repo create ecolens-api --type space --space_sdk docker -y
```

Replace `ecolens-api` with any name you like. The repo ID will be
`<your-username>/ecolens-api`.

If your CLI version does not support `repo create`, create a **Docker** Space
manually at <https://huggingface.co/new-space>.

### 1.3 Upload the folder

```powershell
cd deploy\hf-space\space
huggingface-cli upload <your-username>/ecolens-api . --repo-type space
```

Use your own username. The upload includes the 94 MB model; it may take a few
minutes. Hugging Face handles large files through its LFS support.

Alternative: use git.

```powershell
git init
git lfs install
git lfs track "*.h5"
git add .
git commit -m "EcoLens inference API"
git remote add origin https://huggingface.co/spaces/<your-username>/ecolens-api
git push -u origin main
```

### 1.4 Wait for the build

Open the Space page. Hugging Face builds the Docker image (the first build is
the slow one because it installs CPU PyTorch). Wait until the status is
**Running**.

### 1.5 Set Space variables

On the Space page go to **Settings → Variables and secrets** and add:

| Name | Value | Why |
| --- | --- | --- |
| `EAGER_LOAD` | `1` | Load the model at container startup |
| `ALLOWED_ORIGINS` | `https://your-app.vercel.app` | Exact Vercel production origin |
| `ALLOWED_ORIGIN_REGEX` | `https://.*\.vercel\.app` | Allows Vercel preview deployments too |

You can set `ALLOWED_ORIGINS` after the Vercel deployment in Step 2. The Space
restarts automatically when variables change.

If you want to test before Vercel exists, localhost is already allowed by the
default regex.

### 1.6 Get the API URL and test it

The direct URL looks like:

```text
https://<your-username>-ecolens-api.hf.space
```

Copy it from the Space's **Embed this Space** menu if the pattern differs.

```powershell
curl.exe https://<your-username>-ecolens-api.hf.space/api/health
```

Expected:

```json
{"status":"ok","modelLoaded":true,"loadError":null,"classes":9}
```

Test a real image:

```powershell
curl.exe -X POST "https://<your-username>-ecolens-api.hf.space/api/predict" `
  -F "file=@visualization/water_bottle.jpg;type=image/jpeg"
```

Expected result includes `"predicted":"Plastic"` and a confidence around 0.94.

> The first request after the Space has been idle can take 30–60 seconds. The
> frontend pings `/api/health` when the page loads, which wakes the Space.

> **Ephemeral storage:** Hugging Face Spaces does not persist the container
> filesystem across restarts. The feedback endpoint writes to
> `api/data/feedback.jsonl`, so those logs are lost when the Space rebuilds or
> restarts. That is fine for a demo. For durable feedback, send it to a
> database or object store instead.

---

## Step 2 — Deploy the website to Vercel

### Option A — CLI

```powershell
cd web

# Set the API URL before building: NEXT_PUBLIC_* is baked in at build time.
npx vercel@latest env add NEXT_PUBLIC_API_URL `
  --environment production `
  --value "https://<your-username>-ecolens-api.hf.space" `
  --yes

# First deployment. Vercel will ask you to link/create a project.
npx vercel@latest --prod
```

Vercel prints the production URL. Copy it, then add the canonical site URL and
redeploy:

```powershell
npx vercel@latest env add NEXT_PUBLIC_SITE_URL `
  --environment production `
  --value "https://<your-project>.vercel.app" `
  --yes

npx vercel@latest --prod
```

Useful commands:

```powershell
npx vercel@latest env ls
npx vercel@latest logs <deployment-url>
npx vercel@latest --prod
```

### Option B — Dashboard

1. Push the repository to GitHub.
2. In Vercel: **Add New → Project → Import** the repository.
3. Set **Root Directory** to `web`.
4. Framework preset: **Next.js** (auto-detected).
5. Add environment variables:

   | Name | Value |
   | --- | --- |
   | `NEXT_PUBLIC_API_URL` | `https://<your-username>-ecolens-api.hf.space` |
   | `NEXT_PUBLIC_SITE_URL` | `https://<your-project>.vercel.app` |

6. Click **Deploy**.

> `NEXT_PUBLIC_*` values are compiled into the client bundle. If you change the
> API URL, you must trigger a **new deployment**, not just a restart.

### Step 2.1 — Finish the CORS loop

Go back to the Hugging Face Space settings and set:

```text
ALLOWED_ORIGINS = https://<your-project>.vercel.app
ALLOWED_ORIGIN_REGEX = https://.*\.vercel\.app
```

The Space restarts. This is required because the browser calls the API
cross-origin.

Test CORS from your machine:

```powershell
curl.exe -i -X OPTIONS "https://<your-username>-ecolens-api.hf.space/api/predict" `
  -H "Origin: https://<your-project>.vercel.app" `
  -H "Access-Control-Request-Method: POST"
```

Look for:

```text
access-control-allow-origin: https://<your-project>.vercel.app
```

---

## Step 3 — Verify end to end

1. Open `https://<your-project>.vercel.app`.
2. Go to **Classify**.
3. Click the **Water bottle** example.
4. The badge on the prediction card must say **Live model**, not **Demo**.
5. Open `/api/health` on the Space and confirm `"status":"ok"`.
6. Submit a thumbs-up/down and check the Space logs for `POST /api/feedback 201`.

If the badge says **Demo**, the frontend cannot reach the API. Check:

- `NEXT_PUBLIC_API_URL` in Vercel (must include `https://`, no trailing slash).
- The Vercel deployment was rebuilt after setting the variable.
- `ALLOWED_ORIGINS` / `ALLOWED_ORIGIN_REGEX` on the Space.
- The Space is running, not paused or building.

---

## Step 4 — Share it with interviewers

Send:

```text
Live demo: https://<your-project>.vercel.app
Model API: https://<your-username>-ecolens-api.hf.space/docs
GitHub:    https://github.com/OmkarS25/Waste_Classification_System
```

Add a short note:

> The classifier runs on a free Hugging Face CPU Space. The first request after
> idle may take up to a minute while the Space wakes; after that inference is
> roughly 200–600 ms. The Vercel site is the frontend. The model is the original
> InceptionV3 transfer-learning model trained on RealWaste (82% held-out
> accuracy, 0.82 macro F1).

---

## Environment variable matrix

### Vercel (frontend)

| Variable | Required | Example |
| --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | yes | `https://omkar-ecolens-api.hf.space` |
| `NEXT_PUBLIC_SITE_URL` | recommended | `https://ecolens.vercel.app` |

### Hugging Face Space (API)

| Variable | Required | Example |
| --- | --- | --- |
| `EAGER_LOAD` | recommended | `1` |
| `ALLOWED_ORIGINS` | yes | `https://ecolens.vercel.app` |
| `ALLOWED_ORIGIN_REGEX` | for previews | `https://.*\.vercel\.app` |

`MODEL_PATH` is optional. The container defaults to `/app/final_model.h5`.

---

## Updating the deployment

### Update the website

```powershell
git add .
git commit -m "Update frontend"
git push origin main
```

Vercel redeploys automatically if the GitHub integration is connected. With the
CLI:

```powershell
cd web
npx vercel@latest --prod
```

### Update the model

1. Replace `final_model.h5` in the repository root.
2. Re-run:

   ```powershell
   .\deploy\hf-space\prepare.ps1
   cd deploy\hf-space\space
   huggingface-cli upload <your-username>/ecolens-api . --repo-type space
   ```

3. Hugging Face rebuilds the Space. Wait for **Running**.
4. Test `/api/health` and one prediction.

### Roll back

- **Vercel:** Deployments → select a previous deployment → **Promote to
  Production**.
- **Hugging Face:** Space → **Files** / commit history → revert the commit, or
  re-upload the previous `final_model.h5` and `api/`.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| Space build fails with PyTorch download errors | Check the Space logs; the Dockerfile installs CPU PyTorch from `download.pytorch.org`. Retry the build once. |
| Space starts but `/api/health` says model not loaded | Confirm `final_model.h5` is at the Space root. Check logs for `MODEL_PATH`. |
| Vercel build fails | Run `npm run build` locally in `web/`; fix errors; redeploy. Ensure Root Directory is `web`. |
| Browser shows **Demo** | API URL or CORS is wrong. Check the browser console/network tab for the failed request. |
| CORS preflight fails | `ALLOWED_ORIGINS` must exactly match the origin (scheme + host, no trailing slash). |
| First prediction times out | Free Space cold start. Wait and retry; the health ping should warm it. |
| Changed env var but site still uses old API | Redeploy; `NEXT_PUBLIC_*` is baked at build time. |
| 413 upload | Keep images under 12 MB; the browser downsizes large images automatically. |
| Camera does not work | Browsers require HTTPS or localhost; Vercel is HTTPS. Allow camera permission. |

---

## Alternative API hosts

The API is a standard Docker image, so it also runs on:

| Host | Notes |
| --- | --- |
| **Render** | Docker web service. Free tier has 512 MB RAM; PyTorch may need the 2 GB paid instance. |
| **Fly.io** | `fly launch` with the Dockerfile; set 1 GB memory; needs a card. |
| **Modal** | Serverless Python; good if you want scale-to-zero and GPU options, but more setup. |
| **Railway** | Simple Docker deploy; paid usage. |
| **Your own VPS** | `docker run -p 8000:8000` behind Caddy/Nginx. |

If you switch hosts, only `NEXT_PUBLIC_API_URL` changes. The API contract is
unchanged.

---

## Cost and limits

| Service | Plan | What you get |
| --- | --- | --- |
| Vercel | Hobby (free) | Plenty for a portfolio site; 100 GB bandwidth/month |
| Hugging Face | CPU Basic (free) | 2 vCPU, 16 GB RAM, sleeps after inactivity |
| Model | local file | 94 MB, no external inference bill |

This is intentionally a **demo/interview** deployment. For real traffic, use a
paid always-on container, add request limits, and monitor latency and memory.
