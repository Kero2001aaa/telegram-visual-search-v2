"""SEARCH API routes."""
from ._common import *

router = APIRouter()

@router.post("/api/search", dependencies=[Depends(require_access)])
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
