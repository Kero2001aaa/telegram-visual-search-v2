"""CORE API routes."""
from ._common import *
from ._common import _unlock_failures, _unlock_blocked_until

router = APIRouter()

@router.get("/health")
async def health():
    """Liveness only: the process is responsive; dependency health belongs to /ready."""
    return {"ok": True, "service": "telegram-visual-search", "version": "2.1.0"}


@router.get("/ready")
async def readiness(request: Request):
    pool = getattr(request.app.state, "db_pool", None)
    if pool is None:
        raise HTTPException(
            status_code=503,
            detail={"ok": False, "database": {"ready": False}, "object_storage": {"configured": object_storage.is_configured(), "ready": False}},
        )
    try:
        if await pool.fetchval("SELECT 1") != 1:
            raise RuntimeError("Database readiness query failed")
    except Exception as error:
        logger.warning("Database readiness probe failed (%s)", type(error).__name__)
        raise HTTPException(
            status_code=503,
            detail={"ok": False, "database": {"ready": False}, "object_storage": {"configured": object_storage.is_configured(), "ready": None}},
        )

    storage_configured = object_storage.is_configured()
    storage_ready: bool | None = None
    degraded_features: list[str] = []
    if storage_configured:
        try:
            storage_ready = await asyncio.to_thread(object_storage.check_bucket)
        except Exception as error:
            logger.warning("Object storage readiness probe failed (%s)", type(error).__name__)
            raise HTTPException(
                status_code=503,
                detail={
                    "ok": False,
                    "database": {"ready": True},
                    "object_storage": {"configured": True, "ready": False},
                },
            )
    else:
        degraded_features = ["reference_image_uploads", "telegram_result_previews"]

    return {
        "ok": True,
        "ready": True,
        "degraded": bool(degraded_features),
        "degraded_features": degraded_features,
        "database": {"ready": True},
        "object_storage": {
            "configured": storage_configured,
            "ready": storage_ready,
            "required_for": ["reference_image_uploads", "telegram_result_previews"],
        },
        "version": "2.1.0",
    }


@router.get("/")
async def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@router.post("/api/auth/unlock")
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


@router.post("/api/auth/lock", dependencies=[Depends(require_access)])
async def lock(response: Response):
    response.delete_cookie(settings.cookie_name, path="/")
    return {"ok": True}


@router.get("/api/state", dependencies=[Depends(require_access)])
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


@router.get("/api/models")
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


@router.get("/api/models/moda/manifest", dependencies=[Depends(require_access)])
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


@router.get("/api/models/moda/onnx", dependencies=[Depends(require_access)])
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
