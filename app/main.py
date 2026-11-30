from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse
from uuid import UUID, uuid4

try:
    import asyncpg
except ImportError:  # API and validation tests do not require a live PostgreSQL driver.
    asyncpg = None  # type: ignore[assignment]
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from PIL import Image, UnidentifiedImageError

from . import db, object_storage
from .config import get_settings
from .core.ranking import candidate_pool_size, rank_candidates
from .core.security import constant_time_password_check, issue_access_cookie, verify_access_cookie
from .model_assets import (
    MAX_ONNX_BYTES as MAX_MODA_ONNX_BYTES,
    ModelAssetInvalid,
    ModelAssetUnavailable,
    fetch_moda_release_manifest,
    open_moda_release_onnx,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("telegram-visual-search-v2")
BASE_DIR = Path(__file__).resolve().parent
settings = get_settings()
_unlock_failures: dict[str, list[float]] = {}
_unlock_blocked_until: dict[str, float] = {}


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.db_pool = None
    if settings.database_url:
        try:
            if asyncpg is None:
                raise RuntimeError("asyncpg package is missing; install requirements.txt")
            pool = await db.open_pool(settings.database_url)
            await db.initialize(pool)
            application.state.db_pool = pool
            logger.info("Database pool ready; schema checked")
        except Exception:
            logger.exception("Database initialization failed")
            raise
    yield
    pool = getattr(application.state, "db_pool", None)
    if pool is not None:
        await pool.close()


app = FastAPI(title="Telegram Visual Search", version="2.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class UnlockBody(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class EmbeddingItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_key: str = Field(min_length=3, max_length=100)
    model_revision: str = Field(min_length=1, max_length=120)
    preprocessing_key: str = Field(min_length=3, max_length=100)
    embedding_kind: Literal["global", "garment_crop", "region_crop"] = "global"
    crop_index: int = Field(default=-1, ge=-1, le=64)
    crop_label: str | None = Field(default=None, max_length=200)
    vector: list[float] = Field(min_length=512, max_length=512)
    is_l2_normalized: bool = True

    @field_validator("vector")
    @classmethod
    def validate_vector(cls, values: list[float]) -> list[float]:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Embedding values must be finite numbers")
        norm = math.sqrt(sum(value * value for value in values))
        if not 0.98 <= norm <= 1.02:
            raise ValueError("Embedding must be L2-normalized (norm between 0.98 and 1.02)")
        return values

    @model_validator(mode="after")
    def validate_crop_identity(self):
        if not self.is_l2_normalized:
            raise ValueError("Only L2-normalized vectors are accepted")
        if self.embedding_kind == "global" and self.crop_index != -1:
            raise ValueError("Global embedding must use crop_index=-1")
        if self.embedding_kind != "global" and self.crop_index < 0:
            raise ValueError("Crop embedding requires a non-negative crop_index")
        return self


class IngestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_type: Literal["reference", "telegram_message"]
    asset_key: str = Field(min_length=3, max_length=220)
    reference_key: str | None = Field(default=None, max_length=180)
    chat_id: int | None = None
    message_id: int | None = None
    chat_title: str | None = Field(default=None, max_length=512)
    message_date: datetime | None = None
    message_url: str | None = Field(default=None, max_length=2048)
    message_caption: str = Field(default="", max_length=4096)
    mime_type: str | None = Field(default=None, max_length=120)
    width: int | None = Field(default=None, gt=0, le=30000)
    height: int | None = Field(default=None, gt=0, le=30000)
    byte_size: int | None = Field(default=None, ge=0, le=100_000_000)
    sha256: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{64}$")
    perceptual_hash: str | None = Field(default=None, max_length=100)
    annotation: dict[str, Any] = Field(default_factory=dict)
    attributes: dict[str, Any] = Field(default_factory=dict)
    # Fast or partial analysis may refresh the global embedding without replacing prior deep enrichment.
    preserve_existing_enrichment: bool = False
    embeddings: list[EmbeddingItem] = Field(min_length=1, max_length=12)

    @field_validator("message_url")
    @classmethod
    def validate_message_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlparse(value)
        if parsed.scheme != "https" or parsed.hostname not in {"t.me", "telegram.me"}:
            raise ValueError("Telegram message URL must be an HTTPS t.me link")
        return value

    @model_validator(mode="after")
    def validate_source(self):
        if self.source_type == "reference":
            if self.preserve_existing_enrichment:
                raise ValueError("Enrichment preservation is only supported for Telegram message assets")
            if not self.reference_key or self.chat_id is not None or self.message_id is not None:
                raise ValueError("Reference assets require reference_key and no Telegram IDs")
        else:
            if self.reference_key is not None or self.chat_id is None or self.message_id is None:
                raise ValueError("Telegram assets require chat_id and message_id")
            if self.chat_id == 0 or self.message_id <= 0:
                raise ValueError("Invalid Telegram chat/message identifier")
            if not self.message_url:
                raise ValueError("Telegram asset requires a message URL")
        if not any(item.embedding_kind == "global" for item in self.embeddings):
            raise ValueError("At least one global image embedding is required")
        identities = [(item.model_key, item.model_revision, item.preprocessing_key,
                       item.embedding_kind, item.crop_index) for item in self.embeddings]
        if len(identities) != len(set(identities)):
            raise ValueError("Duplicate embedding identity in one asset")
        return self


SEARCH_MODES = {
    "exact_visual_match", "same_outfit", "same_category", "similar_style",
    "same_color_palette", "same_cut_different_color", "garment_specific",
}


class ReferenceCompareBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_chat_ids: list[int] = Field(default_factory=list, max_length=200)
    search_mode: str = Field(default="same_outfit", max_length=80)
    top_k: int = Field(default=60, ge=1, le=500)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("selected_chat_ids")
    @classmethod
    def unique_optional_chat_ids(cls, values: list[int]) -> list[int]:
        deduped = list(dict.fromkeys(values))
        if any(value == 0 for value in deduped):
            raise ValueError("Invalid chat ID")
        return deduped

    @field_validator("search_mode")
    @classmethod
    def supported_reference_search_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value


class ReferenceCoverageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_chat_ids: list[int] = Field(default_factory=list, max_length=200)

    @field_validator("selected_chat_ids")
    @classmethod
    def unique_optional_chat_ids(cls, values: list[int]) -> list[int]:
        deduped = list(dict.fromkeys(values))
        if any(value == 0 for value in deduped):
            raise ValueError("Invalid chat ID")
        return deduped


class ReferenceSearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_chat_ids: list[int] = Field(default_factory=list, max_length=200)
    model_key: Literal[
        "fashionclip2_vision_512_v1",
        "moda_fashion_distilled_512d_v1",
    ] = "fashionclip2_vision_512_v1"
    search_mode: str = Field(default="same_outfit", max_length=80)
    top_k: int = Field(default=60, ge=1, le=500)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("selected_chat_ids")
    @classmethod
    def unique_optional_chat_ids(cls, values: list[int]) -> list[int]:
        deduped = list(dict.fromkeys(values))
        if any(value == 0 for value in deduped):
            raise ValueError("Invalid chat ID")
        return deduped

    @field_validator("search_mode")
    @classmethod
    def supported_reference_search_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value


class SearchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query_embedding: list[float] = Field(min_length=512, max_length=512)
    query_crop_embeddings: list[list[float]] = Field(default_factory=list, max_length=6)
    selected_chat_ids: list[int] = Field(min_length=1, max_length=200)
    model_key: str = Field(default="fashionclip2_vision_512_v1", max_length=100)
    model_revision: str = Field(default="main", max_length=120)
    preprocessing_key: str = Field(default="fashionclip224_center_v1", max_length=100)
    search_mode: str = Field(default="same_outfit", max_length=80)
    query_attributes: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=60, ge=1, le=500)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("query_embedding")
    @classmethod
    def check_query_vector(cls, values: list[float]) -> list[float]:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Query embedding contains non-finite values")
        norm = math.sqrt(sum(value * value for value in values))
        if not 0.98 <= norm <= 1.02:
            raise ValueError("Query embedding must be L2-normalized")
        return values

    @field_validator("query_crop_embeddings")
    @classmethod
    def check_crop_vectors(cls, vectors: list[list[float]]) -> list[list[float]]:
        for index, vector in enumerate(vectors):
            if len(vector) != 512:
                raise ValueError(f"Crop embedding {index} must have exactly 512 dimensions")
            if any(not math.isfinite(value) for value in vector):
                raise ValueError(f"Crop embedding {index} contains non-finite values")
            norm = math.sqrt(sum(value * value for value in vector))
            if not 0.98 <= norm <= 1.02:
                raise ValueError(f"Crop embedding {index} must be L2-normalized")
        return vectors

    @field_validator("selected_chat_ids")
    @classmethod
    def unique_chat_ids(cls, values: list[int]) -> list[int]:
        deduped = list(dict.fromkeys(values))
        if any(value == 0 for value in deduped):
            raise ValueError("Invalid chat ID")
        return deduped

    @field_validator("search_mode")
    @classmethod
    def supported_search_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value


class ReferenceAnalysisStatusBody(BaseModel):
    status: Literal["pending", "processing", "failed"]
    error: str | None = Field(default=None, max_length=1000)


class AnnotationBody(BaseModel):
    annotation: dict[str, Any] = Field(default_factory=dict)
    attributes: dict[str, Any] = Field(default_factory=dict)


class CreateJobBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="Visual search", min_length=1, max_length=160)
    search_mode: str = "same_outfit"
    selected_chat_ids: list[int] = Field(min_length=1, max_length=200)
    requested_since: datetime | None = None
    top_k: int = Field(default=60, ge=1, le=500)
    max_messages: int = Field(default=2000, ge=0, le=100000)
    analysis_depth: Literal["fast", "deep"] = "deep"

    @field_validator("search_mode")
    @classmethod
    def check_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value


class BatchIngestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assets: list[IngestBody] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def unique_asset_keys(self):
        keys = [item.asset_key for item in self.assets]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate asset_key in ingest batch")
        if any(item.source_type != "telegram_message" for item in self.assets):
            raise ValueError("Batch ingest accepts Telegram message assets only")
        return self


class CheckpointBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chat_id: int
    chat_title: str = Field(default="", max_length=512)
    last_message_id: int | None = Field(default=None, ge=1)
    last_message_date: datetime | None = None
    scanned_count: int = Field(default=0, ge=0)
    image_count: int = Field(default=0, ge=0)
    indexed_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    status: Literal["running", "paused", "completed", "failed"] = "running"


class JobStatusBody(BaseModel):
    status: Literal["queued", "paused", "completed", "failed", "cancelled"]


class HostRegistrationBody(BaseModel):
    token: str = Field(min_length=40, max_length=128)
    host_label: str = Field(default="Windows laptop", min_length=1, max_length=120)


class HostHeartbeatBody(BaseModel):
    active_job_id: UUID | None = None


class TelegramDialogItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: int
    title: str = Field(min_length=1, max_length=512)
    kind: Literal["group", "channel"]
    username: str | None = Field(default=None, max_length=120)
    entityClass: str = Field(default="", max_length=120)

    @field_validator("id")
    @classmethod
    def nonzero_chat_id(cls, value: int) -> int:
        if value == 0:
            raise ValueError("Chat ID cannot be zero")
        return value


class TelegramDialogsBody(BaseModel):
    items: list[TelegramDialogItem] = Field(max_length=1000)

    @model_validator(mode="after")
    def unique_chat_ids(self):
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("Telegram dialog IDs must be unique")
        return self


class EvaluationSessionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_key: str = Field(min_length=1, max_length=180)
    query_family_id: str = Field(min_length=1, max_length=180)
    search_mode: str
    min_score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    candidate_pool_candidate_ids: list[int] = Field(min_length=1, max_length=2000)
    review_candidate_order_ids: list[int] = Field(min_length=1, max_length=2000)
    fashionclip_retrieved_candidate_ids: list[int] = Field(max_length=2000)
    moda_retrieved_candidate_ids: list[int] = Field(max_length=2000)
    fashionclip_ranked_candidate_ids: list[int] = Field(max_length=1000)
    moda_ranked_candidate_ids: list[int] = Field(max_length=1000)
    fashionclip_model_revision: str = Field(min_length=1, max_length=80)
    fashionclip_preprocessing_key: str = Field(min_length=1, max_length=120)
    moda_model_revision: str = Field(min_length=40, max_length=40)
    moda_preprocessing_key: str = Field(min_length=1, max_length=120)
    judgment_guideline_version: str = Field(default="fashion-relevance-v1", min_length=1, max_length=80)

    @field_validator("search_mode")
    @classmethod
    def evaluation_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value

    @model_validator(mode="after")
    def validate_candidate_membership(self):
        pool = self.candidate_pool_candidate_ids
        if any(value <= 0 for value in pool) or len(pool) != len(set(pool)):
            raise ValueError("Candidate pool must contain unique positive asset IDs")
        pool_set = set(pool)
        if len(self.review_candidate_order_ids) != len(pool) or set(self.review_candidate_order_ids) != pool_set:
            raise ValueError("review_candidate_order_ids must be a permutation of the candidate pool")
        for field_name in (
            "fashionclip_retrieved_candidate_ids", "moda_retrieved_candidate_ids",
            "fashionclip_ranked_candidate_ids", "moda_ranked_candidate_ids",
        ):
            values = getattr(self, field_name)
            if any(value <= 0 for value in values) or len(values) != len(set(values)):
                raise ValueError(f"{field_name} must contain unique positive asset IDs")
            if not set(values).issubset(pool_set):
                raise ValueError(f"{field_name} contains candidates outside the common pool")
        if self.fashionclip_model_revision != "main" and not re.fullmatch(
            r"[a-fA-F0-9]{40}", self.fashionclip_model_revision
        ):
            raise ValueError("FashionCLIP revision must be an immutable SHA or legacy main")
        if not re.fullmatch(r"[a-fA-F0-9]{40}", self.moda_model_revision):
            raise ValueError("MODA revision must be an immutable SHA")
        return self


class FeedbackBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_key: str = Field(min_length=1, max_length=180)
    candidate_asset_id: int = Field(gt=0)
    rating: Literal["relevant", "somewhat_relevant", "irrelevant"]
    reason: str | None = Field(default=None, max_length=500)
    search_mode: str = "same_outfit"
    reviewer_id: str = Field(default="owner", min_length=1, max_length=80)
    review_session_id: UUID | None = None
    reviewed_candidate_order: int | None = Field(default=None, ge=0, le=2000)
    candidate_pool_sha256: str | None = Field(default=None, min_length=64, max_length=64)

    @field_validator("search_mode")
    @classmethod
    def feedback_mode(cls, value: str) -> str:
        if value not in SEARCH_MODES:
            raise ValueError("Unsupported search mode")
        return value

    @field_validator("candidate_pool_sha256")
    @classmethod
    def valid_candidate_pool_digest(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[a-fA-F0-9]{64}", value):
            raise ValueError("candidate_pool_sha256 must be a SHA-256 hex digest")
        return value


def get_pool(request: Request) -> Any:
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None:
        raise HTTPException(status_code=503, detail="قاعدة البيانات غير متصلة. راجع إعداد DATABASE_URL")
    return pool


async def require_access(request: Request) -> None:
    if not verify_access_cookie(request.cookies.get(settings.cookie_name), settings.cookie_signing_key):
        raise HTTPException(status_code=401, detail="افتح التطبيق بكلمة مرور الوصول أولًا")


async def require_processing_host(request: Request, pool: Any = Depends(get_pool)) -> str:
    token = request.headers.get("X-Host-Token", "")
    if len(token) < 40 or len(token) > 128:
        raise HTTPException(status_code=401, detail="Laptop host token is missing or invalid")
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    if not await db.verify_processing_host(pool, token_hash):
        raise HTTPException(status_code=403, detail="This device is not the registered processing host")
    return token_hash


Access = Annotated[None, Depends(require_access)]
Pool = Annotated[Any, Depends(get_pool)]
HostToken = Annotated[str, Depends(require_processing_host)]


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


@app.get("/health")
async def health(request: Request):
    pool = getattr(request.app.state, "db_pool", None)
    db_ok = False
    if pool is not None:
        try:
            db_ok = await pool.fetchval("SELECT 1") == 1
        except Exception:
            db_ok = False
    return {"ok": True, "service": "telegram-visual-search", "version": "2.1.0",
            "database_connected": db_ok, "telegram_session_storage": "browser-encrypted-only"}


@app.get("/ready")
async def readiness(request: Request):
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None:
        raise HTTPException(status_code=503, detail="قاعدة البيانات غير متصلة")
    try:
        if await pool.fetchval("SELECT 1") != 1:
            raise RuntimeError("Database readiness query failed")
    except Exception:
        logger.exception("Readiness check failed")
        raise HTTPException(status_code=503, detail="قاعدة البيانات غير جاهزة")
    return {"ok": True, "database_connected": True, "version": "2.1.0"}


@app.get("/")
async def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/api/auth/unlock")
async def unlock(body: UnlockBody, request: Request, response: Response):
    client_key = request.client.host if request.client else "unknown"
    now = time.time()
    if _unlock_blocked_until.get(client_key, 0) > now:
        raise HTTPException(status_code=429, detail="محاولات كثيرة. انتظر ثم أعد المحاولة")
    failures = [stamp for stamp in _unlock_failures.get(client_key, []) if now - stamp < 600]
    if not constant_time_password_check(body.password, settings.app_password):
        failures.append(now)
        _unlock_failures[client_key] = failures
        if len(failures) >= 5:
            _unlock_blocked_until[client_key] = now + 600
            _unlock_failures[client_key] = []
            raise HTTPException(status_code=429, detail="تم إيقاف محاولات الدخول لمدة 10 دقائق")
        raise HTTPException(status_code=401, detail="كلمة مرور التطبيق غير صحيحة")
    _unlock_failures.pop(client_key, None)
    _unlock_blocked_until.pop(client_key, None)
    response.set_cookie(
        settings.cookie_name,
        issue_access_cookie(settings.cookie_signing_key, settings.cookie_ttl_seconds),
        max_age=settings.cookie_ttl_seconds,
        httponly=True,
        secure=settings.is_production,
        samesite="strict",
        path="/",
    )
    return {"ok": True}


@app.post("/api/auth/lock", dependencies=[Depends(require_access)])
async def lock(response: Response):
    response.delete_cookie(settings.cookie_name, path="/")
    return {"ok": True}


@app.get("/api/state", dependencies=[Depends(require_access)])
async def state(request: Request):
    return {"ok": True, "database_connected": getattr(request.app.state, "db_pool", None) is not None,
            "telegram_session_storage": "browser-encrypted-only"}


MAX_REFERENCE_IMAGE_BYTES = 8 * 1024 * 1024
MAX_REFERENCE_IMAGE_PIXELS = 40_000_000
REFERENCE_IMAGE_FORMATS = {
    "JPEG": ("image/jpeg", ".jpg"),
    "PNG": ("image/png", ".png"),
    "WEBP": ("image/webp", ".webp"),
}


@app.get("/api/references", dependencies=[Depends(require_access)])
async def list_references(pool: Pool):
    return {"ok": True, "items": await db.list_reference_assets(pool)}


@app.post("/api/references", dependencies=[Depends(require_access)])
async def upload_reference(
    pool: Pool,
    file: UploadFile = File(...),
    reference_key: str | None = Form(default=None),
):
    if not object_storage.is_configured():
        raise HTTPException(status_code=503, detail="التخزين المشترك للصور المرجعية غير مُعد")
    content = await file.read(MAX_REFERENCE_IMAGE_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="ملف الصورة فارغ")
    if len(content) > MAX_REFERENCE_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="حجم الصورة أكبر من 8MB")
    try:
        with Image.open(BytesIO(content)) as image:
            image.verify()
        with Image.open(BytesIO(content)) as image:
            image_format = image.format
            width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=415, detail="الملف ليس صورة مدعومة أو أنه تالف")
    details = REFERENCE_IMAGE_FORMATS.get(image_format)
    if details is None:
        raise HTTPException(status_code=415, detail="الامتدادات المدعومة: JPG وPNG وWEBP فقط")
    mime_type, extension = details
    if width < 1 or height < 1 or width > 30000 or height > 30000:
        raise HTTPException(status_code=400, detail="أبعاد الصورة غير صالحة")
    if width * height > MAX_REFERENCE_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="دقة الصورة أكبر من الحد المسموح (40 ميجابكسل)")
    if reference_key:
        try:
            reference_key = str(UUID(reference_key))
        except ValueError:
            raise HTTPException(status_code=400, detail="معرّف الصورة المرجعية غير صالح")
    else:
        reference_key = str(uuid4())
    digest = hashlib.sha256(content).hexdigest()
    storage_key = object_storage.build_reference_object_key(reference_key, digest, extension)
    safe_name = Path(file.filename or f"reference{extension}").name[:180]
    old_storage_key = await db.get_reference_storage_key(pool, reference_key)
    try:
        await asyncio.to_thread(object_storage.upload_reference_object, storage_key, content, mime_type)
        asset_id = await db.create_reference_asset(
            pool,
            reference_key=reference_key,
            original_filename=safe_name,
            mime_type=mime_type,
            width=width,
            height=height,
            byte_size=len(content),
            sha256=digest,
            storage_key=storage_key,
        )
    except ValueError as error:
        if storage_key != old_storage_key:
            try:
                await asyncio.to_thread(object_storage.delete_reference_object, storage_key)
            except Exception:
                logger.warning("Could not clean up rejected reference object", exc_info=True)
        raise HTTPException(status_code=409, detail=str(error))
    except Exception:
        if storage_key != old_storage_key:
            try:
                await asyncio.to_thread(object_storage.delete_reference_object, storage_key)
            except Exception:
                logger.warning("Could not clean up failed reference upload", exc_info=True)
        logger.exception("Reference image upload failed")
        raise HTTPException(status_code=500, detail="تعذر حفظ الصورة المرجعية")
    if old_storage_key and old_storage_key != storage_key:
        try:
            await asyncio.to_thread(object_storage.delete_reference_object, old_storage_key)
        except Exception:
            logger.exception("Replaced reference object cleanup failed")
    return {
        "ok": True,
        "asset_id": asset_id,
        "reference": {
            "id": reference_key, "name": safe_name, "mime_type": mime_type,
            "width": width, "height": height, "byte_size": len(content),
            "sha256": digest, "analysis_status": "pending", "embedding_ready": False,
        },
    }


@app.get("/api/references/{reference_key}/image", dependencies=[Depends(require_access)])
async def read_reference_image(reference_key: str, pool: Pool):
    storage_key = await db.get_reference_storage_key(pool, reference_key)
    if not storage_key:
        raise HTTPException(status_code=404, detail="الصورة المرجعية غير موجودة")
    try:
        content, content_type = await asyncio.to_thread(
            object_storage.download_reference_object, storage_key
        )
    except Exception:
        logger.exception("Reference image download failed")
        raise HTTPException(status_code=502, detail="تعذر استرجاع الصورة المرجعية من التخزين")
    if content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="نوع الصورة المخزن غير مدعوم")
    return Response(
        content=content,
        media_type=content_type,
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


@app.patch("/api/references/{reference_key}/analysis", dependencies=[Depends(require_access)])
async def set_reference_analysis_status(
    reference_key: str, body: ReferenceAnalysisStatusBody, pool: Pool
):
    updated = await db.update_reference_analysis_status(
        pool, reference_key, body.status, body.error
    )
    if not updated:
        raise HTTPException(status_code=404, detail="الصورة المرجعية غير موجودة")
    return {"ok": True, "status": body.status}


MAX_TELEGRAM_PREVIEW_BYTES = 256 * 1024
MAX_TELEGRAM_PREVIEW_WIDTH = 320
MAX_TELEGRAM_PREVIEW_HEIGHT = 420


@app.put("/api/assets/{asset_id}/preview", dependencies=[Depends(require_access)])
async def upload_telegram_asset_preview(
    asset_id: int, pool: Pool, token_hash: HostToken, file: UploadFile = File(...)
):
    if asset_id <= 0:
        raise HTTPException(status_code=400, detail="معرّف الصورة غير صالح")
    if not object_storage.is_configured():
        raise HTTPException(status_code=503, detail="التخزين المشترك لمعاينات النتائج غير مُعد")
    content = await file.read(MAX_TELEGRAM_PREVIEW_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="ملف المعاينة فارغ")
    if len(content) > MAX_TELEGRAM_PREVIEW_BYTES:
        raise HTTPException(status_code=413, detail="حجم المعاينة أكبر من 256KB")
    try:
        with Image.open(BytesIO(content)) as image:
            image.verify()
        with Image.open(BytesIO(content)) as image:
            image_format = image.format
            width, height = image.size
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=415, detail="ملف المعاينة ليس صورة صالحة")
    if image_format != "JPEG":
        raise HTTPException(status_code=415, detail="يجب أن تكون معاينة النتيجة بصيغة JPEG")
    if (
        width < 1 or height < 1
        or width > MAX_TELEGRAM_PREVIEW_WIDTH
        or height > MAX_TELEGRAM_PREVIEW_HEIGHT
    ):
        raise HTTPException(status_code=413, detail="أبعاد المعاينة أكبر من 320×420")
    digest = hashlib.sha256(content).hexdigest()
    storage_key = object_storage.build_preview_object_key(asset_id, digest)
    try:
        await asyncio.to_thread(object_storage.upload_preview_object, storage_key, content)
        found, old_storage_key = await db.replace_telegram_asset_preview_key(
            pool, asset_id, storage_key
        )
        if not found:
            await asyncio.to_thread(object_storage.delete_preview_object, storage_key)
            raise HTTPException(status_code=404, detail="صورة تيليجرام المفهرسة غير موجودة")
    except HTTPException:
        raise
    except Exception:
        logger.exception("Telegram result preview upload failed")
        try:
            current_key = await db.get_telegram_asset_preview_key(pool, asset_id)
            if current_key != storage_key:
                await asyncio.to_thread(object_storage.delete_preview_object, storage_key)
        except Exception:
            logger.warning("Could not clean up failed preview object", exc_info=True)
        raise HTTPException(status_code=500, detail="تعذر حفظ معاينة نتيجة البحث")
    if old_storage_key and old_storage_key != storage_key:
        try:
            await asyncio.to_thread(object_storage.delete_preview_object, old_storage_key)
        except Exception:
            logger.exception("Replaced Telegram preview cleanup failed")
    return {"ok": True, "asset_id": asset_id, "preview_bytes": len(content)}


@app.get("/api/assets/{asset_id}/preview", dependencies=[Depends(require_access)])
async def read_telegram_asset_preview(asset_id: int, pool: Pool):
    storage_key = await db.get_telegram_asset_preview_key(pool, asset_id)
    if not storage_key:
        raise HTTPException(status_code=404, detail="معاينة الصورة غير موجودة")
    try:
        content, content_type = await asyncio.to_thread(
            object_storage.download_preview_object, storage_key
        )
    except Exception:
        logger.exception("Telegram result preview download failed")
        raise HTTPException(status_code=502, detail="تعذر استرجاع معاينة النتيجة")
    if content_type != "image/jpeg":
        raise HTTPException(status_code=415, detail="نوع معاينة النتيجة غير مدعوم")
    return Response(
        content=content,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post("/api/assets/ingest", dependencies=[Depends(require_access)])
async def ingest_asset(body: IngestBody, pool: Pool, token_hash: HostToken):
    try:
        asset_id = await db.upsert_asset_and_embeddings(pool, body.model_dump())
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error))
    except Exception:
        logger.exception("Asset ingest failed")
        raise HTTPException(status_code=500, detail="تعذر حفظ بيانات الصورة والفهرس المتجهي")
    return {"ok": True, "asset_id": asset_id, "asset_key": body.asset_key,
            "stored_image_bytes": body.source_type == "reference",
            "embedding_count": len(body.embeddings)}


@app.post("/api/assets/ingest-batch", dependencies=[Depends(require_access)])
async def ingest_assets_batch(body: BatchIngestBody, pool: Pool, token_hash: HostToken):
    try:
        asset_ids = await db.upsert_assets_batch(pool, [item.model_dump() for item in body.assets])
    except Exception:
        logger.exception("Batch asset ingest failed")
        raise HTTPException(status_code=500, detail="تعذر حفظ دفعة الصور والفهارس المتجهية")
    all_references = bool(body.assets) and all(item.source_type == "reference" for item in body.assets)
    return {"ok": True, "asset_ids": asset_ids, "count": len(asset_ids),
            "stored_image_bytes": all_references}


EMBEDDING_MODEL_PROFILES = {
    "fashionclip2_vision_512_v1": {
        "model_key": "fashionclip2_vision_512_v1",
        # Resolve the exact revision stored with this reference; do not assume all devices use main.
        "model_revision": None,
        "preprocessing_key": "fashionclip224_center_v1",
    },
    "moda_fashion_distilled_512d_v1": {
        "model_key": "moda_fashion_distilled_512d_v1",
        "model_revision": "5db870476a54eb48b5c24b4e17243c953fd03056",
        "preprocessing_key": "moda_siglip224_squash_bicubic_v1",
    },
}


@app.post("/api/references/{reference_key}/search", dependencies=[Depends(require_access)])
async def search_by_reference(reference_key: UUID, body: ReferenceSearchBody, pool: Pool):
    """Search from persisted reference vectors; the browser sends only an ID and options."""
    profile = EMBEDDING_MODEL_PROFILES[body.model_key]
    try:
        query = await db.get_reference_search_data(
            pool, str(reference_key),
            profile["model_key"], profile["model_revision"], profile["preprocessing_key"],
        )
        if query is None:
            raise HTTPException(
                status_code=409,
                detail="الصورة المرجعية لم يكتمل تحليلها أو لا تحتوي على embedding للنموذج النشط.",
            )
        pool_limit = candidate_pool_size(body.top_k)
        candidates = await db.search_assets(
            pool, query["query_embedding"], query["query_crop_embeddings"],
            body.selected_chat_ids, query["model_key"], query["model_revision"],
            query["preprocessing_key"], pool_limit,
        )
        ranked, diagnostics = rank_candidates(
            candidates, query["query_attributes"], body.search_mode, body.top_k, body.min_score,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Reference vector search failed")
        raise HTTPException(status_code=500, detail="فشل البحث البصري بالصورة المرجعية")
    return {
        "ok": True, "items": ranked, "count": len(ranked), "mode": body.search_mode,
        "model_key": query["model_key"], "model_revision": query["model_revision"],
        "score_semantics": "mode_weighted_ranking_signal_not_probability",
        "diagnostics": diagnostics,
        "scope": "selected_chats" if body.selected_chat_ids else "all_indexed_chats",
    }


@app.post("/api/references/{reference_key}/compare", dependencies=[Depends(require_access)])
async def compare_reference_models(reference_key: UUID, body: ReferenceCompareBody, pool: Pool):
    """Run both encoders on the same persisted reference and candidate scope."""
    labels = {
        "fashionclip2_vision_512_v1": "FashionCLIP 2.0",
        "moda_fashion_distilled_512d_v1": "MODA Fashion Distilled 512D",
    }
    results = []
    review_candidate_by_id: dict[int, dict[str, Any]] = {}
    for model_key, label in labels.items():
        profile = EMBEDDING_MODEL_PROFILES[model_key]
        try:
            query = await db.get_reference_search_data(
                pool, str(reference_key),
                profile["model_key"], profile["model_revision"], profile["preprocessing_key"],
            )
            if query is None:
                results.append({
                    "model_key": model_key, "label": label, "available": False,
                    "reason": "reference_vector_missing", "items": [], "count": 0,
                })
                continue
            pool_limit = min(20, candidate_pool_size(body.top_k))
            candidates = await db.search_assets(
                pool, query["query_embedding"], query["query_crop_embeddings"],
                body.selected_chat_ids, query["model_key"], query["model_revision"],
                query["preprocessing_key"], pool_limit,
            )
            ranked, diagnostics = rank_candidates(
                candidates, query["query_attributes"], body.search_mode, body.top_k, body.min_score,
            )
            retrieved_ids = [int(item["asset_id"]) for item in candidates]
            ranked_ids = [int(item["asset_id"]) for item in ranked]
            for candidate in candidates:
                asset_id = int(candidate["asset_id"])
                if asset_id not in review_candidate_by_id:
                    review_candidate_by_id[asset_id] = {
                        key: candidate.get(key) for key in (
                            "asset_id", "asset_key", "chat_id", "message_id", "chat_title",
                            "message_date", "message_url", "message_caption", "mime_type",
                            "sha256", "width", "height", "byte_size", "annotation_json", "attributes_json",
                        )
                    }
            results.append({
                "model_key": model_key, "model_revision": query["model_revision"],
                "preprocessing_key": query["preprocessing_key"],
                "label": label, "available": True, "items": ranked, "count": len(ranked),
                "retrieved_candidate_asset_ids": retrieved_ids,
                "ranked_candidate_ids": ranked_ids,
                "diagnostics": diagnostics,
            })
        except Exception:
            logger.exception("Paired reference model comparison failed for %s", model_key)
            raise HTTPException(status_code=500, detail="فشل تشغيل مقارنة محركي البحث")
    return {
        "ok": True, "models": results, "mode": body.search_mode,
        "review_candidate_items": list(review_candidate_by_id.values()),
        "scope": "selected_chats" if body.selected_chat_ids else "all_indexed_chats",
        "evaluation_candidate_pool_limit_per_model": 20,
        "score_semantics": "mode_weighted_ranking_signal_not_probability",
    }


@app.post("/api/references/{reference_key}/coverage", dependencies=[Depends(require_access)])
async def reference_index_coverage(reference_key: UUID, body: ReferenceCoverageBody, pool: Pool):
    """Return indexed-image coverage for both models using the selected reference's exact identities."""
    labels = {
        "fashionclip2_vision_512_v1": "FashionCLIP 2.0",
        "moda_fashion_distilled_512d_v1": "MODA Fashion Distilled 512D",
    }
    results = []
    for model_key, label in labels.items():
        profile = EMBEDDING_MODEL_PROFILES[model_key]
        query = await db.get_reference_search_data(
            pool, str(reference_key), profile["model_key"], profile["model_revision"],
            profile["preprocessing_key"],
        )
        if query is None:
            results.append({
                "model_key": model_key, "label": label, "available": False,
                "reason": "reference_vector_missing", "coverage": None,
            })
            continue
        coverage = await db.get_search_index_coverage(
            pool, model_key=query["model_key"], model_revision=query["model_revision"],
            preprocessing_key=query["preprocessing_key"], chat_ids=body.selected_chat_ids,
        )
        results.append({
            "model_key": model_key, "label": label, "available": True,
            "model_revision": query["model_revision"], "coverage": coverage,
        })
    return {
        "ok": True, "models": results,
        "scope": "selected_chats" if body.selected_chat_ids else "all_indexed_chats",
    }


@app.post("/api/search", dependencies=[Depends(require_access)])
async def search(body: SearchBody, pool: Pool, token_hash: HostToken):
    try:
        pool_limit = candidate_pool_size(body.top_k)
        candidates = await db.search_assets(
            pool, body.query_embedding, body.query_crop_embeddings, body.selected_chat_ids,
            body.model_key, body.model_revision, body.preprocessing_key, pool_limit,
        )
        ranked, diagnostics = rank_candidates(
            candidates, body.query_attributes, body.search_mode, body.top_k, body.min_score,
        )
    except Exception:
        logger.exception("Vector search failed")
        raise HTTPException(status_code=500, detail="فشل البحث في الفهرس المتجهي")
    return {"ok": True, "items": ranked, "count": len(ranked), "mode": body.search_mode,
            "model_key": body.model_key, "model_revision": body.model_revision,
            "diagnostics": diagnostics,
            "score_semantics": "mode_weighted_ranking_signal_not_probability"}


@app.delete("/api/references/{reference_key}", dependencies=[Depends(require_access)])
async def delete_reference(reference_key: str, pool: Pool):
    storage_key = await db.get_reference_storage_key(pool, reference_key)
    if storage_key is None:
        raise HTTPException(status_code=404, detail="الصورة المرجعية غير موجودة")
    deleted = await db.delete_reference_asset(pool, reference_key)
    if not deleted:
        raise HTTPException(status_code=404, detail="الصورة المرجعية غير موجودة")
    try:
        await asyncio.to_thread(object_storage.delete_reference_object, storage_key)
    except Exception:
        logger.exception("Reference object cleanup failed after metadata deletion")
    return {"ok": True, "deleted": 1}


@app.delete("/api/references", dependencies=[Depends(require_access)])
async def delete_references(pool: Pool):
    storage_keys = await db.list_reference_storage_keys(pool)
    deleted = await db.delete_all_reference_assets(pool)
    for storage_key in storage_keys:
        try:
            await asyncio.to_thread(object_storage.delete_reference_object, storage_key)
        except Exception:
            logger.exception("Reference object cleanup failed during bulk deletion")
    return {"ok": True, "deleted": deleted}


@app.put("/api/assets/{asset_id}/annotation", dependencies=[Depends(require_access)])
async def update_annotation(asset_id: int, body: AnnotationBody, pool: Pool):
    if not await db.update_asset_annotation(pool, asset_id, body.annotation, body.attributes):
        raise HTTPException(status_code=404, detail="الصورة غير موجودة في الفهرس")
    human_approved = bool((body.annotation.get("provenance") or {}).get("human_approved", False))
    return {"ok": True, "asset_id": asset_id, "human_approved": human_approved}


@app.post("/api/jobs", dependencies=[Depends(require_access)])
async def new_job(body: CreateJobBody, pool: Pool):
    job_id = uuid4()
    try:
        await db.create_job(pool, job_id=job_id, title=body.title, search_mode=body.search_mode,
                            selected_chat_ids=body.selected_chat_ids,
                            requested_since=body.requested_since, top_k=body.top_k,
                            max_messages=body.max_messages, analysis_depth=body.analysis_depth)
    except Exception:
        logger.exception("Could not create search job")
        raise HTTPException(status_code=500, detail="تعذر إنشاء مهمة البحث")
    return {"ok": True, "job_id": str(job_id), "status": "queued"}


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_access)])
async def read_job(job_id: UUID, pool: Pool):
    job = await db.get_job(pool, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="مهمة البحث غير موجودة")
    return {"ok": True, "job": job}


@app.put("/api/jobs/{job_id}/checkpoint", dependencies=[Depends(require_access)])
async def update_checkpoint(job_id: UUID, body: CheckpointBody, pool: Pool, token_hash: HostToken):
    try:
        await db.checkpoint_chat(pool, job_id, body.model_dump())
    except LookupError:
        raise HTTPException(status_code=403, detail="هذه المجموعة ليست ضمن المهمة")
    except Exception:
        logger.exception("Checkpoint update failed")
        raise HTTPException(status_code=500, detail="تعذر حفظ نقطة الاستئناف")
    return {"ok": True, "job_id": str(job_id), "chat_id": str(body.chat_id), "status": body.status}


@app.post("/api/jobs/{job_id}/pause-request", dependencies=[Depends(require_access)])
async def request_job_pause(job_id: UUID, pool: Pool):
    result = await db.request_job_pause(pool, job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="مهمة البحث غير موجودة أو انتهت")
    return {"ok": True, **result}


@app.patch("/api/jobs/{job_id}/status", dependencies=[Depends(require_access)])
async def change_job_status(
    job_id: UUID, body: JobStatusBody, pool: Pool, request: Request
):
    if body.status == "queued":
        if not await db.requeue_job(pool, job_id):
            raise HTTPException(status_code=409, detail="لا يمكن الاستئناف قبل تأكيد الإيقاف وحفظ نقطة الاستئناف")
    else:
        token = request.headers.get("X-Host-Token", "")
        if len(token) < 40 or not await db.verify_processing_host(
            pool, hashlib.sha256(token.encode("utf-8")).hexdigest()
        ):
            raise HTTPException(status_code=403, detail="تحديث حالة تنفيذ المهمة مسموح لجهاز اللابتوب فقط")
        if not await db.set_job_status(pool, job_id, body.status):
            raise HTTPException(status_code=404, detail="مهمة البحث غير موجودة")
    return {"ok": True, "status": body.status}


@app.post("/api/host/register", dependencies=[Depends(require_access)])
async def register_laptop_host(body: HostRegistrationBody, pool: Pool):
    token_hash = hashlib.sha256(body.token.encode("utf-8")).hexdigest()
    await db.register_processing_host(pool, token_hash, body.host_label)
    return {"ok": True, "registered": True}


@app.get("/api/host/status", dependencies=[Depends(require_access)])
async def laptop_host_status(pool: Pool):
    return {"ok": True, **(await db.get_processing_host_status(pool))}


@app.post("/api/host/heartbeat")
async def laptop_host_heartbeat(body: HostHeartbeatBody, pool: Pool, token_hash: HostToken):
    await db.heartbeat_processing_host(pool, body.active_job_id)
    return {"ok": True, "server_time": datetime.utcnow().isoformat() + "Z"}


@app.get("/api/host/next-job")
async def laptop_host_next_job(pool: Pool, token_hash: HostToken):
    job_id = await db.claim_next_job(pool)
    if job_id is None:
        return {"ok": True, "job": None}
    job = await db.get_job(pool, job_id)
    return {"ok": True, "job": job}


@app.put("/api/telegram/dialogs", dependencies=[Depends(require_access)])
async def sync_telegram_dialogs(body: TelegramDialogsBody, pool: Pool):
    await db.replace_telegram_dialogs(pool, [item.model_dump() for item in body.items])
    return {"ok": True, "count": len(body.items)}


@app.get("/api/telegram/dialogs", dependencies=[Depends(require_access)])
async def read_telegram_dialogs(pool: Pool):
    items = await db.list_telegram_dialogs(pool)
    return {"ok": True, "items": items}


@app.delete("/api/telegram/chats/{chat_id}/indexed-assets", dependencies=[Depends(require_access)])
async def delete_indexed_chat_assets(chat_id: int, pool: Pool):
    if chat_id == 0:
        raise HTTPException(status_code=400, detail="معرّف المحادثة غير صالح")
    active = await pool.fetchval(
        """SELECT EXISTS(
             SELECT 1 FROM search_jobs
             WHERE status IN ('queued','running','paused')
               AND $1=ANY(selected_chat_ids)
           )""",
        chat_id,
    )
    if active:
        raise HTTPException(
            status_code=409,
            detail="أوقف أو ألغِ مهام الفحص المرتبطة بهذه المحادثة قبل حذف فهرسها.",
        )
    preview_keys = await db.list_telegram_preview_keys_for_chat(pool, chat_id)
    try:
        for key in preview_keys:
            await asyncio.to_thread(object_storage.delete_preview_object, key)
    except Exception:
        logger.exception("Telegram preview cleanup failed; database rows were retained for retry")
        raise HTTPException(
            status_code=502,
            detail="تعذر حذف إحدى معاينات التخزين. لم تُحذف بيانات الفهرس؛ أعد المحاولة.",
        )
    deleted = await db.delete_telegram_assets_for_chat(pool, chat_id)
    return {
        "ok": True,
        "chat_id": str(chat_id),
        "deleted_assets": deleted,
        "deleted_previews": len(preview_keys),
        "telegram_messages_untouched": True,
    }


@app.post("/api/evaluation/sessions", dependencies=[Depends(require_access)])
async def create_blind_evaluation_session(body: EvaluationSessionBody, pool: Pool):
    session_id = uuid4()
    digest = hashlib.sha256(
        "\n".join(sorted(str(value) for value in body.candidate_pool_candidate_ids)).encode("utf-8")
    ).hexdigest()
    try:
        await db.create_evaluation_session(
            pool,
            session_id=session_id,
            reference_key=body.reference_key,
            query_family_id=body.query_family_id,
            search_mode=body.search_mode,
            split="test",
            min_score_threshold=body.min_score_threshold,
            judgment_guideline_version=body.judgment_guideline_version,
            candidate_pool_candidate_ids=body.candidate_pool_candidate_ids,
            review_candidate_order_ids=body.review_candidate_order_ids,
            candidate_pool_sha256=digest,
            fashionclip_retrieved_candidate_ids=body.fashionclip_retrieved_candidate_ids,
            moda_retrieved_candidate_ids=body.moda_retrieved_candidate_ids,
            fashionclip_ranked_candidate_ids=body.fashionclip_ranked_candidate_ids,
            moda_ranked_candidate_ids=body.moda_ranked_candidate_ids,
            fashionclip_model_revision=body.fashionclip_model_revision,
            fashionclip_preprocessing_key=body.fashionclip_preprocessing_key,
            moda_model_revision=body.moda_model_revision,
            moda_preprocessing_key=body.moda_preprocessing_key,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception:
        logger.exception("Blind evaluation session creation failed")
        raise HTTPException(status_code=500, detail="تعذر إنشاء جلسة المراجعة المعماة")
    return {"ok": True, "session_id": str(session_id), "candidate_pool_sha256": digest,
            "candidate_count": len(body.candidate_pool_candidate_ids)}


@app.get("/api/evaluation/sessions/{session_id}", dependencies=[Depends(require_access)])
async def read_blind_evaluation_session(session_id: UUID, pool: Pool):
    try:
        session = await db.get_evaluation_session(pool, session_id, reviewer_id="owner")
    except Exception:
        logger.exception("Blind evaluation session restore failed")
        raise HTTPException(status_code=500, detail="تعذر استعادة جلسة المراجعة المعماة")
    if session is None:
        raise HTTPException(status_code=404, detail="جلسة المراجعة غير موجودة")
    return {"ok": True, **session}


@app.get("/api/evaluation/export", dependencies=[Depends(require_access)])
async def export_blind_evaluation(pool: Pool):
    try:
        rows = await db.export_evaluation_rows(pool)
    except Exception:
        logger.exception("Blind evaluation export failed")
        raise HTTPException(status_code=500, detail="تعذر تصدير أحكام التقييم")
    return {"ok": True, "count": len(rows), "rows": rows}


@app.post("/api/feedback", dependencies=[Depends(require_access)])
async def feedback(body: FeedbackBody, pool: Pool):
    try:
        await db.save_feedback(
            pool, reference_key=body.reference_key,
            candidate_asset_id=body.candidate_asset_id,
            rating=body.rating, reason=body.reason, search_mode=body.search_mode,
            reviewer_id=body.reviewer_id, review_session_id=body.review_session_id,
            reviewed_candidate_order=body.reviewed_candidate_order,
            candidate_pool_sha256=body.candidate_pool_sha256,
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error))
    except Exception:
        logger.exception("Feedback save failed")
        raise HTTPException(status_code=500, detail="تعذر حفظ تقييم نتيجة البحث")
    return {"ok": True}


@app.get("/api/models")
async def models():
    registry = json.loads((BASE_DIR.parent / "models" / "model_registry.json").read_text(encoding="utf-8"))
    analysis = registry["analysis_model_manifest"]
    return {
        # Keep the legacy key for older frontends; new clients use embedding_models.
        "embedding": {"key": "fashionclip2_vision_512_v1",
                      "revision_strategy": "immutable_huggingface_commit_sha_at_download",
                      "legacy_revision": "main", "dimensions": 512,
                      "download_required": True},
        "embedding_models": [
            {
                "key": "fashionclip2_vision_512_v1",
                "revision_strategy": "immutable_huggingface_commit_sha_at_download",
                "legacy_revision": "main",
                "preprocessing_key": "fashionclip224_center_v1",
                "dimensions": 512,
                "label": "FashionCLIP 2.0",
                "role": "fallback",
                "is_active_default": True,
                "search_enabled": True,
                "local_onnx_import_required": False,
            },
            {
                "key": "moda_fashion_distilled_512d_v1",
                "revision": "5db870476a54eb48b5c24b4e17243c953fd03056",
                "preprocessing_key": "moda_siglip224_squash_bicubic_v1",
                "dimensions": 512,
                "label": "MODA Fashion Distilled 512D (experimental)",
                "role": "experimental_candidate",
                "activation_status": registry["moda_distribution"]["activation_status"],
                "quality_accepted": False,
                "search_enabled": True,
                "local_onnx_import_required": True,
                "onnx_import_only": True,
            },
        ],
        "analysis": [
            {
                "key": "florence-2-base-ft",
                "provider": analysis["models"]["florence"]["model_id"],
                "revision": analysis["models"]["florence"]["revision"],
                "preprocessing_key": analysis["models"]["florence"]["preprocessing_key"],
                "tasks": analysis["models"]["florence"]["tasks"],
            },
            {
                "key": "siglip-base-patch16-224",
                "provider": analysis["models"]["siglip"]["model_id"],
                "revision": analysis["models"]["siglip"]["revision"],
                "preprocessing_key": analysis["models"]["siglip"]["preprocessing_key"],
                "score_semantics": analysis["models"]["siglip"]["score_semantics"],
            },
        ],
        "analysis_model_manifest": analysis,
        "runtime_policy": registry["model_runtime_policy"],
        "moda_distribution": registry["moda_distribution"],
        "custom_finetuning": {"status": "NOT_TRAINED", "reason": "Insufficient human-judged real image pairs"},
    }


@app.get("/api/models/moda/manifest", dependencies=[Depends(require_access)])
async def moda_model_manifest():
    try:
        return await asyncio.to_thread(fetch_moda_release_manifest)
    except ModelAssetUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error))
    except ModelAssetInvalid as error:
        logger.exception("Pinned MODA release manifest failed validation")
        raise HTTPException(status_code=502, detail=str(error))
    except Exception:
        logger.exception("Pinned MODA release manifest could not be retrieved")
        raise HTTPException(status_code=502, detail="تعذر استرجاع Manifest نموذج MODA")


@app.get("/api/models/moda/onnx", dependencies=[Depends(require_access)])
async def moda_model_onnx():
    try:
        upstream, content_length = await asyncio.to_thread(open_moda_release_onnx)
    except ModelAssetUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error))
    except ModelAssetInvalid as error:
        logger.exception("Pinned MODA ONNX metadata failed validation")
        raise HTTPException(status_code=502, detail=str(error))
    except Exception:
        logger.exception("Pinned MODA ONNX asset could not be opened")
        raise HTTPException(status_code=502, detail="تعذر استرجاع ملف MODA ONNX")

    async def stream_model():
        total = 0
        try:
            while True:
                chunk = await asyncio.to_thread(upstream.read, 1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_MODA_ONNX_BYTES:
                    raise RuntimeError("MODA ONNX release exceeded the 1.5GB stream limit.")
                yield chunk
            if content_length is not None and total != content_length:
                raise RuntimeError(
                    f"MODA ONNX stream ended at {total} bytes; expected {content_length}."
                )
        finally:
            await asyncio.to_thread(upstream.close)

    headers = {
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
        "X-Model-Release": "moda-fashion-512d-onnx-v1.0.0",
    }
    if content_length is not None:
        headers["Content-Length"] = str(content_length)
    return StreamingResponse(stream_model(), media_type="application/octet-stream", headers=headers)
