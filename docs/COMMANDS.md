# Command cheat sheet

Copy-paste commands for daily work and deployment. Full explanations live in
[`RUNBOOK.md`](RUNBOOK.md) and [`DEPLOYMENT.md`](DEPLOYMENT.md).

---

## Local setup

```powershell
python -m pip install -r api/requirements.txt
cd web
npm install
cd ..
```

## Run locally

```powershell
# One command (Windows)
.\run.ps1

# Or two terminals:
python -m uvicorn api.main:app --reload --port 8000
cd web; npm run dev
```

| Service | URL |
| --- | --- |
| Website | <http://localhost:3000> |
| API | <http://127.0.0.1:8000> |
| Swagger | <http://127.0.0.1:8000/docs> |

## Quality checks

```powershell
cd web
npm run lint
npx tsc --noEmit
npm run build
npm run start
```

## API tests

```powershell
curl.exe http://127.0.0.1:8000/api/health
curl.exe http://127.0.0.1:8000/api/meta

curl.exe -X POST http://127.0.0.1:8000/api/predict `
  -F "file=@visualization/water_bottle.jpg;type=image/jpeg"

curl.exe -X POST http://127.0.0.1:8000/api/feedback `
  -H "Content-Type: application/json" `
  -d '{"predicted":"Plastic","actual":"correct","confidence":0.95}'
```

## Model sanity check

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

## Docker (test the Hugging Face image)

```powershell
.\deploy\hf-space\prepare.ps1
cd deploy\hf-space\space
docker build -t ecolens-api:test .
docker run --rm -p 8011:8000 ecolens-api:test
```

```powershell
curl.exe http://127.0.0.1:8011/api/health
curl.exe -X POST http://127.0.0.1:8011/api/predict `
  -F "file=@..\..\..\visualization\water_bottle.jpg;type=image/jpeg"
```

## Deploy the API to Hugging Face Spaces

```powershell
.\deploy\hf-space\prepare.ps1

huggingface-cli login
huggingface-cli repo create ecolens-api --type space --space_sdk docker -y

cd deploy\hf-space\space
huggingface-cli upload <your-username>/ecolens-api . --repo-type space
```

Space settings:

```text
EAGER_LOAD=1
ALLOWED_ORIGINS=https://<your-project>.vercel.app
ALLOWED_ORIGIN_REGEX=https://.*\.vercel\.app
```

Test:

```powershell
curl.exe https://<your-username>-ecolens-api.hf.space/api/health
curl.exe -X POST "https://<your-username>-ecolens-api.hf.space/api/predict" `
  -F "file=@visualization/water_bottle.jpg;type=image/jpeg"
```

## Deploy the website to Vercel

```powershell
cd web

npx vercel@latest login

npx vercel@latest env add NEXT_PUBLIC_API_URL `
  --environment production `
  --value "https://<your-username>-ecolens-api.hf.space" `
  --yes

npx vercel@latest --prod

# After the first deploy, set the canonical URL and redeploy:
npx vercel@latest env add NEXT_PUBLIC_SITE_URL `
  --environment production `
  --value "https://<your-project>.vercel.app" `
  --yes

npx vercel@latest --prod
```

## CORS check

```powershell
curl.exe -i -X OPTIONS "https://<your-username>-ecolens-api.hf.space/api/predict" `
  -H "Origin: https://<your-project>.vercel.app" `
  -H "Access-Control-Request-Method: POST"
```

Look for `access-control-allow-origin`.

## Git

```powershell
git status
git add README.md how_to_run.md requirements.txt .gitignore .opencode api deploy docs run.ps1 web
git commit -m "Build EcoLens React site and deployment setup"
git push origin main
```

> `deploy/hf-space/space/` is intentionally git-ignored. Upload it directly to
> Hugging Face, not to GitHub.

## Stop local servers

```powershell
# Find the process using a port
Get-NetTCPConnection -LocalPort 3000,8000 -State Listen |
  Select-Object LocalPort,OwningProcess

# Stop it (replace PID)
taskkill /PID <pid> /T /F
```
