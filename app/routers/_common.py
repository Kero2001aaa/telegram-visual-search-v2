"""Shared imports and process-scoped dependencies for API routers."""
from __future__ import annotations
import asyncio, hashlib, json, logging, math, re, secrets, time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse
from uuid import UUID, uuid4
try:
    import asyncpg
except ImportError:
    asyncpg = None  # type: ignore[assignment]
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image, UnidentifiedImageError
from .. import db, object_storage
from ..config import get_settings
from ..core.ranking import candidate_pool_size, rank_candidates
from ..core.security import constant_time_password_check, issue_access_cookie, verify_access_cookie
from ..model_assets import (
    MAX_ONNX_BYTES as MAX_MODA_ONNX_BYTES, ModelAssetInvalid, ModelAssetUnavailable,
    fetch_moda_release_manifest, open_moda_release_onnx,
)
from ..api.dependencies import Access, HostToken, Pool, get_pool, require_access, require_processing_host
from ..schemas import *
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("telegram-visual-search-v2")
BASE_DIR = Path(__file__).resolve().parents[1]
settings = get_settings()

MAX_REFERENCE_IMAGE_BYTES = 8 * 1024 * 1024
MAX_REFERENCE_IMAGE_PIXELS = 40_000_000
REFERENCE_IMAGE_FORMATS = {
    "JPEG": ("image/jpeg", ".jpg"),
    "PNG": ("image/png", ".png"),
    "WEBP": ("image/webp", ".webp"),
}
MAX_TELEGRAM_PREVIEW_BYTES = 256 * 1024
MAX_TELEGRAM_PREVIEW_WIDTH = 320
MAX_TELEGRAM_PREVIEW_HEIGHT = 420

EMBEDDING_MODEL_PROFILES = {
    "fashionclip2_vision_512_v1": {
        "model_key": "fashionclip2_vision_512_v1",
        "model_revision": None,
        "preprocessing_key": "fashionclip224_center_v1",
    },
    "moda_fashion_distilled_512d_v1": {
        "model_key": "moda_fashion_distilled_512d_v1",
        "model_revision": "5db870476a54eb48b5c24b4e17243c953fd03056",
        "preprocessing_key": "moda_siglip224_squash_bicubic_v1",
    },
}
_unlock_failures: dict[str, list[float]] = {}
_unlock_blocked_until: dict[str, float] = {}
__all__ = [name for name in globals() if not name.startswith("_")]
