# Deploying: Vercel (frontend) + a container host (backend)

**Vercel only hosts the website.** The Python API (scikit-learn models, NLTK data) needs a host that runs a
container or a long-lived Python process: Render, Railway, Fly.io or Hugging Face Spaces (Docker).
Putting the API on Vercel serverless is not recommended: the scientific Python stack is large, requests have
time limits, and loading models on every cold start is slow. Check each provider's current limits and pricing
yourself; they change and I have not tested a live deployment.

## 0. Before you start (on your laptop, once)

```bash
cd backend
python train.py --csv /path/Amazon_Unlocked_Mobile.csv --out models --semeval-dir bench_data
ls -lh models          # note the file sizes
```

* `models/` must be in the Git repo (or baked into the image). GitHub rejects files over 100 MB; use Git LFS if needed.
* Optional showcase data: `python scripts/make_sample.py --csv /path/Amazon_Unlocked_Mobile.csv --rows 2000`
  writes `frontend/public/sample.csv`. A "Try the sample dataset" button then appears on the Dataset page, so visitors
  can see the dashboard without uploading anything. Check the dataset's licence before publishing a sample.

## 1. Backend on Render

The repository includes `render.yaml`, which defines the backend Docker service.

1. Push the repo to GitHub.
2. In Render, choose **New -> Blueprint** and select the repository.
3. Render reads `render.yaml` and creates the `absa-api` service.
4. Confirm that the service plan is **Free**. The repository's `render.yaml` sets
   `plan: free`; do not select a paid plan.
5. When prompted for `ALLOWED_ORIGINS`, enter `http://localhost:3000` temporarily.
   You will replace it with the Vercel URL after the frontend is deployed.
6. Deploy, then open `https://<your-render-service>.onrender.com/health`.
   Expect `{"status":"ok","models_loaded":true,...}`.

Optional environment variables:

* `MAX_UPLOAD_MB` (default `25`)
* `MAX_ROWS_HARD` (default `10000`)
* `RATE_LIMIT_PER_MIN` (default `60`; set to `0` to disable)

Free tiers often sleep when idle, so the first request after a pause can take a long time. Open the app a minute
before a demo. Hugging Face Spaces, Railway and Fly.io work the same way with the same Dockerfile.

## 2. Frontend on Vercel

1. Vercel -> Add New Project -> import the same repo.
2. **Root Directory:** `frontend`. Framework: Next.js (auto-detected).
3. Environment variable (Production **and** Preview):
   `NEXT_PUBLIC_API_URL` = `/api`
4. Add:
   `API_PROXY_TARGET` = `https://<your-render-service>.onrender.com`
   (HTTPS, no trailing slash).
5. Deploy. If you change either variable later you must **redeploy**.
6. Go back to Render, set `ALLOWED_ORIGINS` to the final Vercel URL, for example
   `https://my-absa.vercel.app` (no trailing slash), and redeploy the backend.
   Add custom domains to this comma-separated list if you use them.

CSV uploads go from the browser straight to the API, so Vercel's request-size limit does not apply.

## 3. Checklist

* [ ] `https://<your-api>/health` shows `models_loaded: true`
* [ ] The nav bar of the deployed app shows a green "API ready"
* [ ] Analyze page works; Dataset page works with the sample button or your CSV
* [ ] Chrome menu -> "Install app" is offered (HTTPS is required; Vercel provides it)

## 4. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "API unreachable" in the nav bar | wrong `NEXT_PUBLIC_API_URL`, API asleep, or not https. Redeploy the frontend after fixing. |
| Browser console: CORS error | the Vercel URL is missing from `ALLOWED_ORIGINS` (must match exactly, including `https://`). |
| `/health` says `no_models` | `models/` was not in the repo/image. Run `train.py`, commit `backend/models`, redeploy. |
| Upload fails with 413 | file larger than `MAX_UPLOAD_MB`; raise it or upload a smaller sample. |
| Many 429 responses | `RATE_LIMIT_PER_MIN` reached; raise it or set 0 to disable. |


## Why not GitHub Pages?

GitHub Pages only serves static files. It cannot run Python, so it cannot host the API or the models.
You could in principle host a static export of the frontend there, but that needs extra Next.js configuration
(static export, base path, service-worker paths) and you would still need a separate backend. Vercel is simpler
for the frontend. Do not try to host the backend on Pages.

## Free backend walkthrough: Hugging Face Spaces (Docker)

Configuration facts (from Hugging Face's Docker Spaces docs): the Space's `README.md` carries a YAML block with
`sdk: docker` and `app_port`. `backend/README.md` already has it (`app_port: 8000`, matching the Dockerfile).
I have not run a live deployment, so check the Space's build logs if anything fails.

1. huggingface.co -> New Space -> SDK **Docker** (blank template), visibility **Public**.
2. On your laptop:
   ```bash
   git clone https://huggingface.co/spaces/<your-user>/<space-name>
   cp -r absa-app/backend/{Dockerfile,README.md,requirements.txt,lexicon.py,absa_engine.py,main.py,models} <space-name>/
   cd <space-name>
   git lfs install && git lfs track "*.joblib"
   git add . && git commit -m "ABSA API" && git push
   ```
   (Hugging Face needs Git LFS/Xet for large files; use an access token as the password when git asks.)
3. Wait for the build. Your API URL is `https://<your-user>-<space-name>.hf.space`; open `/health`.
4. Space -> Settings -> Variables: add `ALLOWED_ORIGINS` = your Vercel URL (after step 2 of the Vercel section).
5. Free Spaces can sleep when idle and have limited CPU/RAM (check current limits). Wake it before a demo.
