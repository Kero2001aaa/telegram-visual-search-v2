"""ASSETS API routes."""
from ._common import *
from ..object_storage_cleanup import discard_uncommitted_object

router = APIRouter()

@router.put("/api/assets/{asset_id}/preview", dependencies=[Depends(require_access)])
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
        found, _old_storage_key = await db.replace_telegram_asset_preview_key(
            pool, asset_id, storage_key
        )
        if not found:
            await discard_uncommitted_object(pool, "preview", storage_key, logger)
            raise HTTPException(status_code=404, detail="صورة تيليجرام المفهرسة غير موجودة")
    except HTTPException:
        raise
    except Exception:
        logger.exception("Telegram result preview upload failed")
        try:
            current_key = await db.get_telegram_asset_preview_key(pool, asset_id)
            if current_key != storage_key:
                await discard_uncommitted_object(pool, "preview", storage_key, logger)
        except Exception:
            logger.warning(
                "Could not determine whether failed preview upload was committed; "
                "enqueueing idempotent cleanup for database reference check",
                exc_info=True,
            )
            try:
                await db.enqueue_object_cleanup(pool, "preview", storage_key)
            except Exception:
                logger.exception("Could not persist failed preview cleanup intent")
        raise HTTPException(status_code=500, detail="تعذر حفظ معاينة نتيجة البحث")
    return {"ok": True, "asset_id": asset_id, "preview_bytes": len(content)}


@router.get("/api/assets/{asset_id}/preview", dependencies=[Depends(require_access)])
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


@router.post("/api/assets/ingest", dependencies=[Depends(require_access)])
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


@router.post("/api/assets/ingest-batch", dependencies=[Depends(require_access)])
async def ingest_assets_batch(body: BatchIngestBody, pool: Pool, token_hash: HostToken):
    try:
        asset_ids = await db.upsert_assets_batch(pool, [item.model_dump() for item in body.assets])
    except Exception:
        logger.exception("Batch asset ingest failed")
        raise HTTPException(status_code=500, detail="تعذر حفظ دفعة الصور والفهارس المتجهية")
    all_references = bool(body.assets) and all(item.source_type == "reference" for item in body.assets)
    return {"ok": True, "asset_ids": asset_ids, "count": len(asset_ids),
            "stored_image_bytes": all_references}


@router.put("/api/assets/{asset_id}/annotation", dependencies=[Depends(require_access)])
async def update_annotation(asset_id: int, body: AnnotationBody, pool: Pool):
    if not await db.update_asset_annotation(pool, asset_id, body.annotation, body.attributes):
        raise HTTPException(status_code=404, detail="الصورة غير موجودة في الفهرس")
    human_approved = bool((body.annotation.get("provenance") or {}).get("human_approved", False))
    return {"ok": True, "asset_id": asset_id, "human_approved": human_approved}
