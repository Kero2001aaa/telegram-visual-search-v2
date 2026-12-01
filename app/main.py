"""FastAPI application composition and backwards-compatible exports."""
from __future__ import annotations
import hashlib
import logging
from pathlib import Path

from PIL import Image, UnidentifiedImageError
try:
    import asyncpg
except ImportError:
    asyncpg = None  # type: ignore[assignment]
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from . import db, object_storage
from .config import get_settings
from .api.dependencies import Access, HostToken, Pool, get_pool, require_access, require_processing_host
from .lifecycle import create_lifespan
from .schemas import *
from .routers import core, references, assets, search, jobs, hosts, telegram, evaluation
from .routers._common import (
    EMBEDDING_MODEL_PROFILES, MAX_REFERENCE_IMAGE_BYTES, MAX_REFERENCE_IMAGE_PIXELS, REFERENCE_IMAGE_FORMATS,
    MAX_TELEGRAM_PREVIEW_BYTES, MAX_TELEGRAM_PREVIEW_WIDTH, MAX_TELEGRAM_PREVIEW_HEIGHT,
)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("telegram-visual-search-v2")
BASE_DIR = Path(__file__).resolve().parent
settings = get_settings()
lifespan = create_lifespan(settings, db, asyncpg, logger, object_storage)
app = FastAPI(title="Telegram Visual Search", version="2.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' blob: data:; "
        "connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co "
        "https://cas-bridge.xethub.hf.co https://cdn-lfs.hf.co "
        "wss://*.web.telegram.org wss://pluto.web.telegram.org; "
        "worker-src 'self' blob:; font-src 'self' data:; object-src 'none'; "
        "base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
    )
    response.headers.setdefault("Cache-Control", "no-store")
    return response

app.include_router(core.router)
app.include_router(references.router)
app.include_router(assets.router)
app.include_router(search.router)
app.include_router(jobs.router)
app.include_router(hosts.router)
app.include_router(telegram.router)
app.include_router(evaluation.router)
