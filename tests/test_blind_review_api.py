import asyncio
import hashlib
from uuid import uuid4

from app.routers import evaluation
from app.schemas import ReferenceBlindReviewBody


def test_server_blind_review_session_hides_model_attribution(monkeypatch):
    reference_sha = "f" * 64
    duplicate_sha = "a" * 64
    other_sha = "b" * 64
    third_sha = "c" * 64
    model_revisions = {
        "fashionclip2_vision_512_v1": "main",
        "moda_fashion_distilled_512d_v1": "5db870476a54eb48b5c24b4e17243c953fd03056",
    }
    candidates_by_model = {
        "fashionclip2_vision_512_v1": [
            {"asset_id": 11, "asset_key": "asset-11", "sha256": duplicate_sha, "cosine_similarity": 0.80},
            {"asset_id": 22, "asset_key": "asset-22", "sha256": other_sha, "cosine_similarity": 0.70},
            {"asset_id": 33, "asset_key": "asset-33", "sha256": duplicate_sha, "cosine_similarity": 0.95},
        ],
        "moda_fashion_distilled_512d_v1": [
            {"asset_id": 44, "asset_key": "asset-44", "sha256": duplicate_sha, "cosine_similarity": 0.90},
            {"asset_id": 55, "asset_key": "asset-55", "sha256": third_sha, "cosine_similarity": 0.75},
        ],
    }
    persisted = {}

    async def fake_reference_data(_pool, _reference_key, model_key, _revision, preprocessing_key):
        return {
            "sha256": reference_sha,
            "query_embedding": [0.0] * 512,
            "query_crop_embeddings": [],
            "query_attributes": {},
            "model_key": model_key,
            "model_revision": model_revisions[model_key],
            "preprocessing_key": preprocessing_key,
        }

    async def fake_search_assets(
        _pool, _embedding, _crops, _chat_ids, model_key, _revision, _preprocessing, _limit
    ):
        return [dict(item) for item in candidates_by_model[model_key]]

    async def fake_create_session(_pool, **kwargs):
        persisted.update(kwargs)

    monkeypatch.setattr(evaluation.db, "get_reference_search_data", fake_reference_data)
    monkeypatch.setattr(evaluation.db, "search_assets", fake_search_assets)
    monkeypatch.setattr(evaluation.db, "create_evaluation_session", fake_create_session)

    reference_key = uuid4()
    body = ReferenceBlindReviewBody(
        selected_chat_ids=[],
        search_mode="exact_visual_match",
        top_k=20,
        min_score=0.0,
    )
    response = asyncio.run(
        evaluation.create_server_blind_evaluation_session(reference_key, body, None)
    )

    assert response["candidate_count"] == 3
    assert response["query_family_id"] == f"sha256:{reference_sha}"
    assert {item["asset_id"] for item in response["review_candidate_items"]} == {11, 22, 55}
    assert all(set(item) == {"asset_id", "asset_key", "sha256"} for item in response["review_candidate_items"])
    assert set(response["review_candidate_order_ids"]) == {11, 22, 55}
    assert len(response["review_candidate_order_ids"]) == 3
    assert not {
        "models", "model_key", "model_revision", "fashionclip", "moda",
        "ranking_score", "score_components", "diagnostics",
    }.intersection(response)

    expected_digest = hashlib.sha256(
        "\n".join(sorted(("11", "22", "55"))).encode("utf-8")
    ).hexdigest()
    assert response["candidate_pool_sha256"] == expected_digest
    assert persisted["candidate_pool_candidate_ids"] == [11, 22, 55]
    assert persisted["fashionclip_retrieved_candidate_ids"] == [11, 22]
    assert persisted["moda_retrieved_candidate_ids"] == [11, 55]
    assert persisted["fashionclip_ranked_candidate_ids"] == [11, 22]
    assert persisted["moda_ranked_candidate_ids"] == [11, 55]
