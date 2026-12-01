from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app, get_pool, require_access
from app.routers import evaluation, references

REFERENCE_KEY = "123e4567-e89b-12d3-a456-426614174000"
FASHIONCLIP_KEY = "fashionclip2_vision_512_v1"
MODA_KEY = "moda_fashion_distilled_512d_v1"
MODA_REVISION = "5db870476a54eb48b5c24b4e17243c953fd03056"


def _candidate(asset_id: int, digest: str) -> dict:
    return {
        "asset_id": asset_id,
        "asset_key": f"tg:-100123:{asset_id}",
        "chat_id": "-100123",
        "message_id": str(asset_id),
        "chat_title": "Private Telegram group",
        "message_url": f"https://t.me/c/123/{asset_id}",
        "message_caption": "private caption",
        "mime_type": "image/jpeg",
        "sha256": digest,
        "width": 100,
        "height": 120,
        "byte_size": 1200,
        "annotation_json": {"hidden_model_attribute": "hidden"},
        "attributes_json": {"hidden_score": 0.99},
    }


def _paired_comparison() -> dict:
    return {
        "ok": True,
        "models": [
            {
                "model_key": FASHIONCLIP_KEY,
                "model_revision": "main",
                "preprocessing_key": "fashionclip224_center_v1",
                "available": True,
                "retrieved_candidate_asset_ids": [101, 102],
                "ranked_candidate_ids": [102, 101],
                "items": [{"asset_id": 102, "ranking_score": 0.99}],
                "ranking_evidence": {
                    "101": {"ranking_score": 0.90, "score_components": {"global_image_cosine": 0.9, "mode_match": 1.0}},
                    "102": {"ranking_score": 0.99, "score_components": {"global_image_cosine": 0.99, "mode_match": 1.0}},
                },
                "diagnostics": {"ranking_score": 0.99},
            },
            {
                "model_key": MODA_KEY,
                "model_revision": MODA_REVISION,
                "preprocessing_key": "moda_siglip224_squash_bicubic_v1",
                "available": True,
                "retrieved_candidate_asset_ids": [103, 101],
                "ranked_candidate_ids": [103, 101],
                "items": [{"asset_id": 103, "ranking_score": 0.91}],
                "ranking_evidence": {
                    "101": {"ranking_score": 0.88, "score_components": {"global_image_cosine": 0.88, "mode_match": 1.0}},
                    "103": {"ranking_score": 0.91, "score_components": {"global_image_cosine": 0.91, "mode_match": 1.0}},
                },
                "diagnostics": {"ranking_score": 0.91},
            },
        ],
        "review_candidate_items": [
            _candidate(101, "a" * 64),
            _candidate(102, "a" * 64),
            _candidate(103, "b" * 64),
        ],
        "scope": "all_indexed_chats",
    }


def _client() -> TestClient:
    app.dependency_overrides[require_access] = lambda: None
    app.dependency_overrides[get_pool] = lambda: object()
    return TestClient(app)


def _reset() -> None:
    app.dependency_overrides.clear()


def test_blind_session_builds_candidate_pool_and_model_evidence_on_server(monkeypatch):
    captured = {}

    async def compare(reference_key, body, pool):
        captured["compare"] = (str(reference_key), body.model_dump())
        return _paired_comparison()

    async def list_references(pool):
        return [{"id": REFERENCE_KEY, "sha256": "c" * 64}]

    async def get_existing_split(pool, query_family_id):
        return None

    async def create_session(pool, **kwargs):
        captured["session"] = kwargs

    monkeypatch.setattr(evaluation, "_run_reference_model_comparison", compare)
    monkeypatch.setattr(evaluation.db, "list_reference_assets", list_references)
    monkeypatch.setattr(evaluation.db, "create_evaluation_session", create_session)
    monkeypatch.setattr(evaluation.db, "get_evaluation_split", get_existing_split)
    client = _client()
    try:
        response = client.post("/api/evaluation/sessions", json={
            "reference_key": REFERENCE_KEY,
            "selected_chat_ids": [],
            "search_mode": "same_outfit",
            "top_k": 60,
            "min_score_threshold": 0.0,
        })
    finally:
        client.close()
        _reset()

    assert response.status_code == 200, response.text
    payload = response.json()
    assert set(payload) == {"ok", "session_id", "candidate_pool_sha256", "candidate_count"}
    assert payload["candidate_count"] == 2
    assert "models" not in str(payload).lower()
    stored = captured["session"]
    assert stored["candidate_pool_candidate_ids"] == [101, 103]
    assert set(stored["review_candidate_order_ids"]) == {101, 103}
    assert stored["query_family_id"] == "sha256:" + "c" * 64
    assert stored["fashionclip_retrieved_candidate_ids"] == [101]
    assert stored["fashionclip_ranked_candidate_ids"] == [101]
    assert stored["moda_retrieved_candidate_ids"] == [103, 101]
    assert stored["moda_ranked_candidate_ids"] == [103, 101]
    assert stored["fashionclip_model_revision"] == "main"
    assert stored["moda_model_revision"] == MODA_REVISION
    assert stored["split"] == evaluation.evaluation_split_for_family("sha256:" + "c" * 64)
    assert stored["ranking_evidence"]["fashionclip"]["101"]["ranking_score"] == 0.90
    assert stored["ranking_evidence"]["moda"]["103"]["score_components"]["mode_match"] == 1.0
    assert payload["candidate_pool_sha256"] == stored["candidate_pool_sha256"]


def test_blind_session_rejects_browser_supplied_model_evidence(monkeypatch):
    client = _client()
    try:
        response = client.post("/api/evaluation/sessions", json={
            "reference_key": REFERENCE_KEY,
            "selected_chat_ids": [],
            "search_mode": "same_outfit",
            "candidate_pool_candidate_ids": [101],
            "review_candidate_order_ids": [101],
            "fashionclip_retrieved_candidate_ids": [101],
            "fashionclip_model_revision": "main",
        })
    finally:
        client.close()
        _reset()
    assert response.status_code == 422


def test_public_compare_route_returns_only_neutral_candidate_assets(monkeypatch):
    async def compare(reference_key, body, pool):
        return _paired_comparison()

    async def no_incomplete_session(pool, reference_key):
        return False

    monkeypatch.setattr(references, "_run_reference_model_comparison", compare)
    monkeypatch.setattr(references.db, "has_incomplete_evaluation_session", no_incomplete_session)
    client = _client()
    try:
        response = client.post(f"/api/references/{REFERENCE_KEY}/compare", json={
            "selected_chat_ids": [],
            "search_mode": "same_outfit",
            "top_k": 60,
            "min_score": 0.0,
        })
    finally:
        client.close()
        _reset()

    assert response.status_code == 200, response.text
    payload = response.json()
    assert set(payload) == {"ok", "candidate_items", "candidate_count", "scope"}
    assert payload["candidate_count"] == 3
    assert all(set(item) == {
        "asset_id", "asset_key", "sha256", "mime_type", "width", "height", "byte_size"
    } for item in payload["candidate_items"])
    serialized = response.text.lower()
    for secret in ("fashionclip", "moda", "model_revision", "ranking_score", "diagnostics", "annotation_json"):
        assert secret not in serialized


def test_reference_search_and_coverage_are_blocked_during_active_blind_review(monkeypatch):
    async def active_session(pool, reference_key):
        return True

    monkeypatch.setattr(references.db, "has_incomplete_evaluation_session", active_session)
    client = _client()
    try:
        search = client.post(f"/api/references/{REFERENCE_KEY}/search", json={})
        coverage = client.post(f"/api/references/{REFERENCE_KEY}/coverage", json={})
    finally:
        client.close()
        _reset()

    assert search.status_code == 409
    assert coverage.status_code == 409



def test_evaluation_split_is_stable_and_grouped_by_query_family():
    family_ids = [f"sha256:{index:064x}" for index in range(1000)]
    assignments = {family: evaluation.evaluation_split_for_family(family) for family in family_ids}
    assert set(assignments.values()) == {"train", "validation", "test"}
    assert all(
        evaluation.evaluation_split_for_family(family) == split
        for family, split in assignments.items()
    )
    counts = {split: list(assignments.values()).count(split) for split in ("train", "validation", "test")}
    assert 450 <= counts["train"] <= 550
    assert 150 <= counts["validation"] <= 250
    assert 250 <= counts["test"] <= 350
