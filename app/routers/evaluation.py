"""EVALUATION API routes."""
from ._common import *
from .references import _run_reference_model_comparison

router = APIRouter()


def _collapse_exact_duplicate_review_candidates(items: list[dict[str, Any]]):
    """Collapse byte-identical assets and map all model result IDs to one reviewer candidate."""
    representatives: dict[str, dict[str, Any]] = {}
    representative_by_asset_id: dict[int, int] = {}
    for item in items:
        asset_id = int(item["asset_id"])
        digest = str(item.get("sha256") or "").strip().lower()
        family_key = f"sha256:{digest}" if re.fullmatch(r"[a-f0-9]{64}", digest) else f"asset:{asset_id}"
        representative = representatives.get(family_key)
        if representative is None or asset_id < int(representative["asset_id"]):
            representatives[family_key] = item
    for item in items:
        asset_id = int(item["asset_id"])
        digest = str(item.get("sha256") or "").strip().lower()
        family_key = f"sha256:{digest}" if re.fullmatch(r"[a-f0-9]{64}", digest) else f"asset:{asset_id}"
        representative_by_asset_id[asset_id] = int(representatives[family_key]["asset_id"])
    candidates = sorted(representatives.values(), key=lambda item: int(item["asset_id"]))
    return candidates, representative_by_asset_id


def _remap_candidate_ids(values: list[int], representative_by_asset_id: dict[int, int]) -> list[int]:
    remapped: list[int] = []
    seen: set[int] = set()
    for value in values:
        representative = representative_by_asset_id.get(int(value))
        if representative is not None and representative not in seen:
            seen.add(representative)
            remapped.append(representative)
    return remapped


def _remap_ranking_evidence(
    evidence: dict[str, dict[str, Any]],
    representative_by_asset_id: dict[int, int],
) -> dict[str, dict[str, Any]]:
    remapped: dict[str, dict[str, Any]] = {}
    for asset_id, item in evidence.items():
        representative = representative_by_asset_id.get(int(asset_id))
        if representative is not None:
            remapped.setdefault(str(representative), item)
    return remapped


def evaluation_split_for_family(query_family_id: str) -> str:
    """Stable 50/20/30 family split; all modes for one family stay in one split."""
    digest = hashlib.sha256(query_family_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 50:
        return "train"
    if bucket < 70:
        return "validation"
    return "test"


@router.post("/api/evaluation/sessions", dependencies=[Depends(require_access)])
async def create_blind_evaluation_session(body: EvaluationSessionBody, pool: Pool):
    try:
        reference_uuid = UUID(body.reference_key)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="معرّف الصورة المرجعية غير صالح")

    compare_body = ReferenceCompareBody(
        selected_chat_ids=body.selected_chat_ids,
        search_mode=body.search_mode,
        top_k=body.top_k,
        min_score=body.min_score_threshold,
    )
    try:
        comparison = await _run_reference_model_comparison(reference_uuid, compare_body, pool)
        models = {item["model_key"]: item for item in comparison["models"]}
        fashionclip = models.get("fashionclip2_vision_512_v1")
        moda = models.get("moda_fashion_distilled_512d_v1")
        if not fashionclip or not moda or not fashionclip.get("available") or not moda.get("available"):
            raise HTTPException(
                status_code=409,
                detail="لا يمكن بدء المراجعة قبل توفر متجهات الصورة المرجعية للنموذجين.",
            )

        reference_items = await db.list_reference_assets(pool)
        reference = next(
            (item for item in reference_items if str(item.get("id")) == str(reference_uuid)),
            None,
        )
        if reference is None:
            raise HTTPException(status_code=404, detail="الصورة المرجعية غير موجودة")
        reference_digest = str(reference.get("sha256") or "").strip().lower()
        query_family_id = (
            f"sha256:{reference_digest}"
            if re.fullmatch(r"[a-f0-9]{64}", reference_digest)
            else f"reference:{reference_uuid}"
        )

        candidates, representative_by_asset_id = _collapse_exact_duplicate_review_candidates(
            comparison["review_candidate_items"]
        )
        candidate_pool_ids = [int(item["asset_id"]) for item in candidates]
        if not candidate_pool_ids:
            raise HTTPException(status_code=409, detail="لم يُرجع النموذجان أي مرشحين قابلين للمراجعة")

        fashionclip_retrieved = _remap_candidate_ids(
            fashionclip["retrieved_candidate_asset_ids"], representative_by_asset_id
        )
        moda_retrieved = _remap_candidate_ids(
            moda["retrieved_candidate_asset_ids"], representative_by_asset_id
        )
        fashionclip_ranked = _remap_candidate_ids(
            fashionclip["ranked_candidate_ids"], representative_by_asset_id
        )
        moda_ranked = _remap_candidate_ids(
            moda["ranked_candidate_ids"], representative_by_asset_id
        )

        existing_split = await db.get_evaluation_split(pool, query_family_id)
        assigned_split = existing_split or evaluation_split_for_family(query_family_id)

        review_order = candidate_pool_ids.copy()
        secrets.SystemRandom().shuffle(review_order)
        digest = hashlib.sha256(
            "\n".join(sorted(str(value) for value in candidate_pool_ids)).encode("utf-8")
        ).hexdigest()
        session_id = uuid4()
        await db.create_evaluation_session(
            pool,
            session_id=session_id,
            reference_key=str(reference_uuid),
            query_family_id=query_family_id,
            search_mode=body.search_mode,
            split=assigned_split,
            min_score_threshold=body.min_score_threshold,
            judgment_guideline_version=body.judgment_guideline_version,
            candidate_pool_candidate_ids=candidate_pool_ids,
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
            ranking_evidence={
                "fashionclip": _remap_ranking_evidence(
                    fashionclip["ranking_evidence"], representative_by_asset_id
                ),
                "moda": _remap_ranking_evidence(
                    moda["ranking_evidence"], representative_by_asset_id
                ),
            },
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception:
        logger.exception("Blind evaluation session creation failed")
        raise HTTPException(status_code=500, detail="تعذر إنشاء جلسة المراجعة المعماة")
    return {
        "ok": True,
        "session_id": str(session_id),
        "candidate_pool_sha256": digest,
        "candidate_count": len(candidate_pool_ids),
    }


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
