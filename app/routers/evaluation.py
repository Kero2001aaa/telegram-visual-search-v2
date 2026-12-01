"""EVALUATION API routes."""
import random

from ._common import *
from ..core.blind_review import (
    collapse_exact_duplicate_review_candidates,
    remap_review_candidate_ids,
)

router = APIRouter()


@router.post("/api/references/{reference_key}/blind-review", dependencies=[Depends(require_access)])
async def create_server_blind_evaluation_session(
    reference_key: UUID, body: ReferenceBlindReviewBody, pool: Pool
):
    """Create a blind-review session without returning model-attributable data."""
    model_keys = (
        "fashionclip2_vision_512_v1",
        "moda_fashion_distilled_512d_v1",
    )
    candidates_by_id: dict[int, dict[str, Any]] = {}
    model_results: dict[str, dict[str, Any]] = {}
    reference_digest = ""

    try:
        for model_key in model_keys:
            profile = EMBEDDING_MODEL_PROFILES[model_key]
            query = await db.get_reference_search_data(
                pool, str(reference_key), profile["model_key"],
                profile["model_revision"], profile["preprocessing_key"],
            )
            if query is None:
                raise HTTPException(
                    status_code=409,
                    detail="الصورة المرجعية لا تحتوي على فهرس مكتمل لكلا النموذجين.",
                )
            if not reference_digest:
                reference_digest = str(query.get("sha256") or "").strip().lower()

            candidates = await db.search_assets(
                pool, query["query_embedding"], query["query_crop_embeddings"],
                body.selected_chat_ids, query["model_key"], query["model_revision"],
                query["preprocessing_key"], min(20, candidate_pool_size(body.top_k)),
            )
            ranked, _diagnostics = rank_candidates(
                candidates, query["query_attributes"], body.search_mode,
                body.top_k, body.min_score,
            )
            for item in candidates:
                asset_id = int(item["asset_id"])
                candidates_by_id.setdefault(asset_id, dict(item))
            model_results[model_key] = {
                "retrieved": [int(item["asset_id"]) for item in candidates],
                "ranked": [int(item["asset_id"]) for item in ranked],
                "model_revision": query["model_revision"],
                "preprocessing_key": query["preprocessing_key"],
            }

        review_candidates, representative_by_asset_id = (
            collapse_exact_duplicate_review_candidates(list(candidates_by_id.values()))
        )
        candidate_ids = sorted(int(item["asset_id"]) for item in review_candidates)
        if not candidate_ids:
            raise HTTPException(
                status_code=409,
                detail="لم يعثر النظام على مرشحين قابلين للمراجعة ضمن النطاق المحدد.",
            )

        fashionclip = model_results["fashionclip2_vision_512_v1"]
        moda = model_results["moda_fashion_distilled_512d_v1"]
        fashionclip_retrieved = remap_review_candidate_ids(
            fashionclip["retrieved"], representative_by_asset_id
        )
        moda_retrieved = remap_review_candidate_ids(
            moda["retrieved"], representative_by_asset_id
        )
        fashionclip_ranked = remap_review_candidate_ids(
            fashionclip["ranked"], representative_by_asset_id
        )
        moda_ranked = remap_review_candidate_ids(
            moda["ranked"], representative_by_asset_id
        )

        review_order = candidate_ids[:]
        random.SystemRandom().shuffle(review_order)
        digest = hashlib.sha256(
            "\n".join(sorted(str(value) for value in candidate_ids)).encode("utf-8")
        ).hexdigest()
        query_family_id = (
            f"sha256:{reference_digest}"
            if re.fullmatch(r"[a-f0-9]{64}", reference_digest)
            else f"reference:{reference_key}"
        )
        session_id = uuid4()

        await db.create_evaluation_session(
            pool,
            session_id=session_id,
            reference_key=str(reference_key),
            query_family_id=query_family_id,
            search_mode=body.search_mode,
            split="test",
            judgment_guideline_version=body.judgment_guideline_version,
            candidate_pool_candidate_ids=candidate_ids,
            review_candidate_order_ids=review_order,
            candidate_pool_sha256=digest,
            fashionclip_retrieved_candidate_ids=fashionclip_retrieved,
            moda_retrieved_candidate_ids=moda_retrieved,
            fashionclip_ranked_candidate_ids=fashionclip_ranked,
            moda_ranked_candidate_ids=moda_ranked,
            fashionclip_model_revision=fashionclip["model_revision"],
            fashionclip_preprocessing_key=fashionclip["preprocessing_key"],
            moda_model_revision=moda["model_revision"],
            moda_preprocessing_key=moda["preprocessing_key"],
            min_score_threshold=body.min_score,
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error))
    except Exception:
        logger.exception("Server-side blind evaluation session creation failed")
        raise HTTPException(status_code=500, detail="تعذر إنشاء جلسة المراجعة المعماة")

    candidate_by_id = {
        int(item["asset_id"]): item for item in review_candidates
    }
    return {
        "ok": True,
        "session_id": str(session_id),
        "reference_key": str(reference_key),
        "query_family_id": query_family_id,
        "search_mode": body.search_mode,
        "min_score_threshold": body.min_score,
        "candidate_pool_sha256": digest,
        "candidate_count": len(candidate_ids),
        "review_candidate_order_ids": review_order,
        "review_candidate_items": [
            {
                "asset_id": asset_id,
                "asset_key": candidate_by_id[asset_id]["asset_key"],
                "sha256": candidate_by_id[asset_id].get("sha256"),
            }
            for asset_id in candidate_ids
        ],
    }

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
async def read_blind_evaluation_session(
    session_id: UUID, pool: Pool, reviewer_id: str = "owner"
):
    reviewer_id = reviewer_id.strip()
    if not reviewer_id or len(reviewer_id) > 80:
        raise HTTPException(status_code=422, detail="معرّف المراجع غير صالح")
    try:
        session = await db.get_evaluation_session(pool, session_id, reviewer_id=reviewer_id)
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
