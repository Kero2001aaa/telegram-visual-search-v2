"""JOBS API routes."""
from ._common import *

router = APIRouter()

@router.post("/api/jobs", dependencies=[Depends(require_access)])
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


@router.get("/api/jobs/{job_id}", dependencies=[Depends(require_access)])
async def read_job(job_id: UUID, pool: Pool):
    job = await db.get_job(pool, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="مهمة البحث غير موجودة")
    return {"ok": True, "job": job}


@router.put("/api/jobs/{job_id}/checkpoint", dependencies=[Depends(require_access)])
async def update_checkpoint(job_id: UUID, body: CheckpointBody, pool: Pool, token_hash: HostToken):
    try:
        await db.checkpoint_chat(pool, job_id, body.model_dump())
    except LookupError:
        raise HTTPException(status_code=403, detail="هذه المجموعة ليست ضمن المهمة")
    except Exception:
        logger.exception("Checkpoint update failed")
        raise HTTPException(status_code=500, detail="تعذر حفظ نقطة الاستئناف")
    return {"ok": True, "job_id": str(job_id), "chat_id": str(body.chat_id), "status": body.status}


@router.post("/api/jobs/{job_id}/pause-request", dependencies=[Depends(require_access)])
async def request_job_pause(job_id: UUID, pool: Pool):
    result = await db.request_job_pause(pool, job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="مهمة البحث غير موجودة أو انتهت")
    return {"ok": True, **result}


@router.patch("/api/jobs/{job_id}/status", dependencies=[Depends(require_access)])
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
