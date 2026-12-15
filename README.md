# ABSA Studio - aspect-based sentiment analysis PWA

FastAPI backend (your notebook models) + Next.js installable PWA.

```
absa-app/
  backend/    FastAPI: /analyze, /batch, /health  +  absa_engine.py (the model code)  +  train.py
  frontend/   Next.js 16 PWA: live analyzer, CSV dashboard, offline history
```

## 1. Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m nltk.downloader punkt punkt_tab vader_lexicon opinion_lexicon

# train from your CSV (needs columns "Reviews" and "Rating"); saves to ./models
python train.py --csv /path/to/Amazon_Unlocked_Mobile.csv --out models

pytest -q                                             # optional: API tests
MODEL_DIR=models ALLOWED_ORIGINS=http://localhost:3000 uvicorn main:app --port 8000
```

| Env var | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `models` | folder written by `train.py` |
| `ALLOWED_ORIGINS` | `http://localhost:3000` | comma-separated frontend origins (CORS) |
| `MAX_UPLOAD_MB` | `25` | CSV size limit |
| `MAX_ROWS_HARD` | `10000` | server-side cap on rows per batch |

## Quick start from a shared ZIP (Windows)

1. Install [Python 3.12](https://www.python.org/downloads/) and [Node.js 22 LTS](https://nodejs.org/).
2. Extract the ZIP to a folder with no spaces in its path, such as `C:\Projects\absa-app`.
3. Open PowerShell in that folder and run:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass
   .\start.ps1
   ```

The script creates the backend virtual environment, installs the locked frontend dependencies from
`package-lock.json`, downloads the required NLTK data, starts both servers, and opens the app.
It does not include your local `.env.local`, `.venv`, `node_modules`, or build/cache files.

## 2. Frontend

```bash
cd frontend
cp .env.example .env.local        # set NEXT_PUBLIC_API_URL
npm install
npm run icons                     # one-off: generates the PWA icons into public/icons
npm run dev                       # http://localhost:3000   (service worker is off in dev)

# production / PWA install test
npm run build && npm start
```

`NEXT_PUBLIC_API_URL` is inlined at **build** time. Change it, then rebuild.

## What the dataset page uses

The Dataset page auto-detects these columns by name (you can change the mapping before running):
`Product Name`, `Brand Name`, `Rating`, `Price`, `Review Votes`, plus the review text.
Each extra column unlocks a view: brand/product scorecard and best/worst per aspect, star rating vs text
(and rating/text mismatches), price quartiles, and helpfulness-weighted scores and complaints.
A text-only CSV still works; those views are simply hidden.

## Benchmarks

`backend/BENCHMARKS.md` has real-data results (SemEval-2014, sentence_polarity) and reproduction commands:

```bash
cd backend && python scripts/get_benchmarks.py
python benchmark.py --data bench_data && python benchmark_overall.py
python train.py --csv <your.csv> --out models --semeval-dir bench_data   # also trains calibrated aspect confidence
```

## 3. Deploy (see DEPLOY.md for the step-by-step guide)

* Frontend -> Vercel (set `NEXT_PUBLIC_API_URL` in project settings; root directory `frontend`).
* Backend -> any container host (Hugging Face Spaces, Render, Railway, Fly.io):
  train locally, then `docker build -t absa-api backend` (the Dockerfile copies `backend/models`).
  Set `ALLOWED_ORIGINS` to your Vercel URL.

## 4. Using the notebook's models

`train.py` pickles classes from `absa_engine`, so models trained with it load in the API.
Models pickled from the notebook (`save_project()`) reference `__main__` and will not load in the API.
