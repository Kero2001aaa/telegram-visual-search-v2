"""EVALUATION API routes."""
from ._common import *

router = APIRouter()

@router.post("/api/evaluation/sessions", dependencies=[Depends(require_access)])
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


@router.get("/api/evaluation/sessions/{session_id}", dependencies=[Depends(require_access)])
async def read_blind_evaluation_session(session_id: UUID, pool: Pool):
    try:
        session = await db.get_evaluation_session(pool, session_id, reviewer_id="owner")
    except Exception:
        logger.exception("Blind evaluation session restore failed")
        raise HTTPException(status_code=500, detail="تعذر استعادة جلسة المراجعة المعماة")
    if session is None:
        raise HTTPException(status_code=404, detail="جلسة المراجعة غير موجودة")
    return {"ok": True, **session}


@router.get("/api/evaluation/export", dependencies=[Depends(require_access)])
async def export_blind_evaluation(pool: Pool):
    try:
        rows = await db.export_evaluation_rows(pool)
    except Exception:
        logger.exception("Blind evaluation export failed")
        raise HTTPException(status_code=500, detail="تعذر تصدير أحكام التقييم")
    return {"ok": True, "count": len(rows), "rows": rows}


@router.post("/api/feedback", dependencies=[Depends(require_access)])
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
