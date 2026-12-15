"""FastAPI service: /analyze (one review), /batch (CSV upload -> dashboard aggregates), /health."""
import collections
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import absa_engine as eng

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("absa.api")

MODEL_DIR = os.environ.get("MODEL_DIR", "models")
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "25"))
MAX_ROWS_HARD = int(os.environ.get("MAX_ROWS_HARD", "10000"))
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "120"))      # per client IP; 0 disables


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        eng.load_models(MODEL_DIR)
    except FileNotFoundError:
        log.error("No models in '%s'. Run: python train.py --csv <file> --out %s", MODEL_DIR, MODEL_DIR)
    yield


app = FastAPI(title="ABSA API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["*"])


_hits: dict = collections.defaultdict(collections.deque)


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    """Tiny in-memory sliding-window limiter (per process). Use a gateway/Redis for multi-instance deployments."""
    if RATE_LIMIT_PER_MIN > 0 and request.method == "POST":
        ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
              or (request.client.host if request.client else "unknown"))
        now, window = time.monotonic(), _hits[ip]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= RATE_LIMIT_PER_MIN:
            return JSONResponse({"detail": "Too many requests. Please slow down."}, status_code=429,
                                headers={"Retry-After": "30"})
        window.append(now)
    return await call_next(request)


def require_models() -> None:
    if not eng.models_ready():
        raise HTTPException(status_code=503, detail="Models are not loaded. Train them first (train.py).")


class AnalyzeRequest(BaseModel):
    review: str = Field(..., min_length=1, max_length=5000)
    use_implicit: bool = True
    compare: bool = False          # also return what the original rule-based code would have said


@app.get("/health")
def health() -> dict:
    cal = eng.aspect_calibrator is not None and eng.aspect_calibrator.fitted
    return {"status": "ok" if eng.models_ready() else "no_models", "models_loaded": eng.models_ready(),
            "aspect_confidence": "calibrated" if cal else "heuristic"}


@app.post("/analyze")
async def analyze(req: AnalyzeRequest) -> dict:
    require_models()
    review = req.review.strip()
    if not review:
        raise HTTPException(status_code=422, detail="Review is empty.")
    return await run_in_threadpool(eng.analyze_for_api, review, req.use_implicit, req.compare)


@app.post("/batch")
async def batch(
    file: UploadFile = File(...),
    column: str = Form("Reviews"),
    product_col: Optional[str] = Form(None),
    brand_col: Optional[str] = Form(None),
    rating_col: Optional[str] = Form(None),
    price_col: Optional[str] = Form(None),
    votes_col: Optional[str] = Form(None),
    max_rows: int = Form(3000),
    use_implicit: bool = Form(True),
) -> dict:
    """Optional columns are auto-detected by name when omitted (Product Name, Brand Name, Rating, Price, Review Votes)."""
    require_models()
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File larger than {MAX_UPLOAD_MB} MB.")
    try:
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read the CSV: {exc}") from exc
    if column not in df.columns:
        raise HTTPException(status_code=400,
                            detail=f"Column '{column}' not found. Available: {list(df.columns)[:30]}")
    chosen = {"product": product_col, "brand": brand_col, "rating": rating_col,
              "price": price_col, "votes": votes_col}
    for key, name in chosen.items():
        if name and name not in df.columns:
            raise HTTPException(status_code=400, detail=f"{key} column '{name}' not found.")
    max_rows = max(1, min(int(max_rows), MAX_ROWS_HARD))
    result = await run_in_threadpool(eng.summarize_dataframe, df, column, chosen, max_rows, use_implicit)
    if result["n_reviews"] == 0:
        raise HTTPException(status_code=400, detail=f"Column '{column}' has no text.")
    return result
