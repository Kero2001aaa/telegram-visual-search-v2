"""REFERENCES API routes."""
from ._common import *

router = APIRouter()

@router.get("/api/references", dependencies=[Depends(require_access)])
async def list_references(pool: Pool):
    return {"ok": True, "items": await db.list_reference_assets(pool)}


@router.post("/api/references", dependencies=[Depends(require_access)])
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


@router.get("/api/references/{reference_key}/image", dependencies=[Depends(require_access)])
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


@router.patch("/api/references/{reference_key}/analysis", dependencies=[Depends(require_access)])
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


@router.post("/api/references/{reference_key}/search", dependencies=[Depends(require_access)])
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


@router.post("/api/references/{reference_key}/compare", dependencies=[Depends(require_access)])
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


@router.post("/api/references/{reference_key}/coverage", dependencies=[Depends(require_access)])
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


@router.delete("/api/references/{reference_key}", dependencies=[Depends(require_access)])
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


@router.delete("/api/references", dependencies=[Depends(require_access)])
async def delete_references(pool: Pool):
    storage_keys = await db.list_reference_storage_keys(pool)
    deleted = await db.delete_all_reference_assets(pool)
    for storage_key in storage_keys:
        try:
            await asyncio.to_thread(object_storage.delete_reference_object, storage_key)
        except Exception:
            logger.exception("Reference object cleanup failed during bulk deletion")
    return {"ok": True, "deleted": deleted}
