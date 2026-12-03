# How to Run the Project

The project now has two parts:

- **`web/`** — the Next.js website (shadcn/ui on Base UI, ReUI and Magic UI registries)
- **`api/`** — the FastAPI inference service that loads `final_model.h5`

The old Streamlit app still works and is documented at the bottom.

---

## 1. Recommended: website + API

### Prerequisites

- Node.js 20.9 or newer
- Python 3.10–3.12

### Install Python dependencies

From the repository root:

```powershell
python -m pip install -r api/requirements.txt
```

### Start the model API

```powershell
python -m uvicorn api.main:app --reload --port 8000
```

- Swagger UI: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/api/health>

### Start the website

In a second terminal:

```powershell
cd web
npm install
npm run dev
```

Open <http://localhost:3000>.

If the API runs somewhere else, copy `web/.env.example` to `web/.env.local` and
change `NEXT_PUBLIC_API_URL`.

### One-command shortcut (Windows)

```powershell
.\run.ps1
```

This opens the API and website in two separate PowerShell windows.

---

## 2. Legacy Streamlit app

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The original modules (`home.py`, `eda.py`, `prediction.py`, `live_detection.py`)
are unchanged. The notebook `model_making.ipynb` documents the training run.

---

## Notes

- No TensorFlow install is required to serve predictions. Keras 3 loads the
  existing `.h5` weights on the PyTorch backend.
- The website works without the API, but the classifier will show a clearly
  labelled **demo** distribution instead of real model output.
- `final_model.h5`, `yolov5l.pt` and the `Dataset/` submodule are large; they
  stay at the repository root.
