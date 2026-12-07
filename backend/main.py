"""FastAPI Application Entrypoint for TrackVision AI."""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database.models import SessionLocal, init_db
from backend.routes.api import router as api_router
from backend.services.auth_service import seed_default_users
from backend.services.job_service import OUTPUT_DIR, ensure_sample_datasets_and_seed


@asynccontextmanager
async def lifespan(_app: FastAPI):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "processed_videos").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "reports").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "uploads").mkdir(parents=True, exist_ok=True)

    init_db()
    db = SessionLocal()
    try:
        seed_default_users(db)
    finally:
        db.close()

    ensure_sample_datasets_and_seed()
    yield


app = FastAPI(
    title="TrackVision AI Platform",
    description="Intelligent Multi-Object Tracking & Adaptive Video Analytics API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")


@app.get("/health")
def health():
    return {"status": "ok", "service": "TrackVision AI"}
