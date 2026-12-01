from __future__ import annotations

from io import BytesIO
from uuid import UUID

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app, get_pool, require_access, require_processing_host


def png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (12, 9), (30, 80, 120)).save(buffer, format="PNG")
    return buffer.getvalue()


def client_with_test_dependencies(monkeypatch):
    import app.main as main

    async def no_incomplete_blind_review(pool, reference_key):
        return False

    monkeypatch.setattr(main.db, "has_incomplete_evaluation_session", no_incomplete_blind_review)
    app.dependency_overrides[require_access] = lambda: None
    app.dependency_overrides[require_processing_host] = lambda: "test-host"
    app.dependency_overrides[get_pool] = lambda: object()
    return TestClient(app)


def reset_dependencies():
    app.dependency_overrides.clear()


def test_reference_upload_stores_valid_image_and_returns_shared_metadata(monkeypatch):
    import app.main as main

    saved = {}
    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    monkeypatch.setattr(main.db, "get_reference_storage_key", lambda *args: _async_value(None))

    def upload(key, content, content_type):
        saved.update(key=key, content=content, content_type=content_type)

    monkeypatch.setattr(main.object_storage, "upload_reference_object", upload)
    async def create_reference_asset(*args, **kwargs):
        return 27

    monkeypatch.setattr(main.db, "create_reference_asset", create_reference_asset)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references",
            files={"file": ("coat.png", png_bytes(), "image/png")},
        )
    finally:
        client.close()
        reset_dependencies()

    assert response.status_code == 200
    reference = response.json()["reference"]
    assert UUID(reference["id"])
    assert reference["name"] == "coat.png"
    assert reference["mime_type"] == "image/png"
    assert reference["width"] == 12
    assert reference["height"] == 9
    assert reference["analysis_status"] == "pending"
    assert reference["embedding_ready"] is False
    assert saved["content_type"] == "image/png"
    assert saved["content"] == png_bytes()
    assert saved["key"].startswith(f"references/{reference['id']}/")


def test_reference_upload_rejects_fake_image_even_with_allowed_extension(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references",
            files={"file": ("fake.png", b"not actually a PNG", "image/png")},
        )
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 415


def test_reference_upload_rejects_files_over_limit(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references",
            files={"file": ("large.png", b"x" * (8 * 1024 * 1024 + 1), "image/png")},
        )
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 413


def test_reference_image_download_is_served_through_authenticated_api(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main.db, "get_reference_storage_key", lambda *args: _async_value("references/test.png"))
    monkeypatch.setattr(
        main.object_storage, "download_reference_object",
        lambda key: (png_bytes(), "image/png"),
    )
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.get("/api/references/123e4567-e89b-12d3-a456-426614174000/image")
    finally:
        client.close()
        reset_dependencies()

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "private, no-store"
    assert response.content == png_bytes()


async def _async_value(value):
    return value


def test_reference_status_updates_are_persisted(monkeypatch):
    import app.main as main

    seen = {}

    async def update(pool, reference_key, status, error):
        seen.update(reference_key=reference_key, status=status, error=error)
        return True

    monkeypatch.setattr(main.db, "update_reference_analysis_status", update)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.patch(
            "/api/references/123e4567-e89b-12d3-a456-426614174000/analysis",
            json={"status": "failed", "error": "model memory limit"},
        )
    finally:
        client.close()
        reset_dependencies()

    assert response.status_code == 200
    assert seen["status"] == "failed"
    assert seen["error"] == "model memory limit"



def test_replacing_reference_image_defers_old_object_cleanup_to_database_outbox(monkeypatch):
    import app.main as main

    reference_id = "123e4567-e89b-12d3-a456-426614174000"
    old_key = f"references/{reference_id}/old.png"
    events = []
    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    monkeypatch.setattr(main.db, "get_reference_storage_key", lambda *args: _async_value(old_key))
    monkeypatch.setattr(
        main.object_storage, "upload_reference_object",
        lambda key, content, mime: events.append(("upload", key)),
    )

    async def save_reference(*args, **kwargs):
        events.append(("save", kwargs["storage_key"]))
        return 31

    monkeypatch.setattr(main.db, "create_reference_asset", save_reference)
    monkeypatch.setattr(
        main.object_storage, "delete_reference_object",
        lambda key: events.append(("delete", key)),
    )
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references",
            data={"reference_key": reference_id},
            files={"file": ("replacement.png", png_bytes(), "image/png")},
        )
    finally:
        client.close()
        reset_dependencies()

    assert response.status_code == 200
    assert [event[0] for event in events] == ["upload", "save"]
    assert events[1][1].startswith(f"references/{reference_id}/")


def test_failed_reference_upload_cleans_only_its_unique_new_object(monkeypatch):
    import app.main as main
    from app import object_storage_cleanup

    async def object_not_referenced(pool, kind, key):
        return False

    monkeypatch.setattr(
        object_storage_cleanup.storage_cleanup, "object_key_is_referenced",
        object_not_referenced,
    )
    reference_id = "123e4567-e89b-12d3-a456-426614174000"
    digest = main.hashlib.sha256(png_bytes()).hexdigest()
    previous_key = main.object_storage.build_reference_object_key(
        reference_id, digest, ".png", "a" * 32
    )
    deleted = []
    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    monkeypatch.setattr(main.db, "get_reference_storage_key", lambda *args: _async_value(previous_key))
    monkeypatch.setattr(main.object_storage, "upload_reference_object", lambda *args: None)

    async def fail_save(*args, **kwargs):
        raise RuntimeError("simulated database failure")

    monkeypatch.setattr(main.db, "create_reference_asset", fail_save)
    monkeypatch.setattr(main.object_storage, "delete_reference_object", lambda key: deleted.append(key))
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references",
            data={"reference_key": reference_id},
            files={"file": ("same.png", png_bytes(), "image/png")},
        )
    finally:
        client.close()
        reset_dependencies()

    assert response.status_code == 500
    assert len(deleted) == 1
    assert deleted[0] != previous_key


def test_ingest_reports_reference_bytes_as_stored_and_telegram_bytes_as_not_stored(monkeypatch):
    import app.main as main

    async def upsert(*args, **kwargs):
        return 42

    monkeypatch.setattr(main.db, "upsert_asset_and_embeddings", upsert)
    client = client_with_test_dependencies(monkeypatch)
    try:
        reference = {
            "source_type": "reference",
            "asset_key": "ref:123e4567-e89b-12d3-a456-426614174000",
            "reference_key": "123e4567-e89b-12d3-a456-426614174000",
            "embeddings": [{
                "model_key": "fashionclip2_vision_512_v1",
                "model_revision": "main",
                "preprocessing_key": "fashionclip224_center_v1",
                "vector": [1.0] + [0.0] * 511,
            }],
        }
        response = client.post("/api/assets/ingest", json=reference)
    finally:
        client.close()
        reset_dependencies()

    assert response.status_code == 200
    assert response.json()["stored_image_bytes"] is True



def test_reference_upload_rejects_extreme_pixel_dimensions(monkeypatch):
    import app.main as main

    class FakeImage:
        format = "PNG"
        size = (10_000, 5_000)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def verify(self):
            return None

    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    monkeypatch.setattr(main.db, "get_reference_storage_key", lambda *args: _async_value(None))
    monkeypatch.setattr(main.Image, "open", lambda *args, **kwargs: FakeImage())
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references",
            files={"file": ("huge.png", png_bytes(), "image/png")},
        )
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 413


def test_reference_ingest_rejects_asset_without_shared_original(monkeypatch):
    import app.main as main

    async def reject_unstored(*args, **kwargs):
        raise ValueError("Reference image must be uploaded to shared storage before indexing")

    monkeypatch.setattr(main.db, "upsert_asset_and_embeddings", reject_unstored)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post("/api/assets/ingest", json={
            "source_type": "reference",
            "asset_key": "ref:123e4567-e89b-12d3-a456-426614174000",
            "reference_key": "123e4567-e89b-12d3-a456-426614174000",
            "embeddings": [{
                "model_key": "fashionclip2_vision_512_v1",
                "model_revision": "main",
                "preprocessing_key": "fashionclip224_center_v1",
                "vector": [1.0] + [0.0] * 511,
            }],
        })
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 409



def test_mobile_reference_search_uses_saved_vector_and_all_chats_by_default(monkeypatch):
    import app.main as main

    calls = {}

    async def load_query(pool, reference_key, model_key, model_revision, preprocessing_key):
        calls["loaded"] = (reference_key, model_key, model_revision, preprocessing_key)
        return {
            "asset_id": 27,
            "query_embedding": [1.0] + [0.0] * 511,
            "query_crop_embeddings": [],
            "query_attributes": {"garment_categories": ["dress"]},
            "model_key": model_key,
            "model_revision": model_revision,
            "preprocessing_key": preprocessing_key,
        }

    async def search(pool, query_vector, crop_vectors, chat_ids, model_key, model_revision, preprocessing_key, candidate_limit):
        calls["search"] = (query_vector, crop_vectors, chat_ids, model_key, model_revision, preprocessing_key, candidate_limit)
        return [{
            "asset_id": 99,
            "asset_key": "tg:-100123:5",
            "chat_id": "-100123",
            "message_id": "5",
            "cosine_similarity": 0.91,
            "crop_similarity": None,
            "attributes_json": {"garment_categories": ["dress"]},
            "annotation_json": {},
            "message_url": "https://t.me/c/123/5",
            "chat_title": "Test group",
        }]

    monkeypatch.setattr(main.db, "get_reference_search_data", load_query)
    monkeypatch.setattr(main.db, "search_assets", search)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references/123e4567-e89b-12d3-a456-426614174000/search",
            json={"top_k": 25, "search_mode": "exact_visual_match"},
        )
    finally:
        client.close()
        reset_dependencies()

    assert response.status_code == 200
    assert response.json()["scope"] == "all_indexed_chats"
    assert response.json()["count"] == 1
    assert calls["loaded"][0] == "123e4567-e89b-12d3-a456-426614174000"
    assert calls["search"][2] == []
    assert calls["search"][0][0] == 1.0
    assert calls["search"][6] == 200
    assert "query_embedding" not in response.request.content.decode()


def test_reference_search_applies_color_filter_before_final_top_k(monkeypatch):
    import app.main as main

    calls = {}

    async def load_query(pool, reference_key, model_key, model_revision, preprocessing_key):
        return {
            "asset_id": 27,
            "query_embedding": [1.0] + [0.0] * 511,
            "query_crop_embeddings": [],
            "query_attributes": {"colors": ["olive green"]},
            "model_key": model_key,
            "model_revision": model_revision,
            "preprocessing_key": preprocessing_key,
        }

    async def search(pool, query_vector, crop_vectors, chat_ids, model_key, model_revision, preprocessing_key, candidate_limit):
        calls["candidate_limit"] = candidate_limit
        return [
            {
                "asset_id": 101, "asset_key": "tg:-100123:101", "chat_id": "-100123",
                "message_id": "101", "cosine_similarity": 0.99, "crop_similarity": None,
                "attributes_json": {"colors": ["red"]}, "annotation_json": {},
                "message_url": "https://t.me/c/123/101", "chat_title": "Red item",
            },
            {
                "asset_id": 102, "asset_key": "tg:-100123:102", "chat_id": "-100123",
                "message_id": "102", "cosine_similarity": 0.55, "crop_similarity": None,
                "attributes_json": {"colors": ["sage green"]}, "annotation_json": {},
                "message_url": "https://t.me/c/123/102", "chat_title": "Green item",
            },
            {
                "asset_id": 103, "asset_key": "tg:-100123:103", "chat_id": "-100123",
                "message_id": "103", "cosine_similarity": 1.0, "crop_similarity": None,
                "attributes_json": {"colors": []}, "annotation_json": {},
                "message_url": "https://t.me/c/123/103", "chat_title": "Unknown color",
            },
        ]

    monkeypatch.setattr(main.db, "get_reference_search_data", load_query)
    monkeypatch.setattr(main.db, "search_assets", search)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references/123e4567-e89b-12d3-a456-426614174000/search",
            json={"top_k": 20, "search_mode": "same_color_palette"},
        )
    finally:
        client.close()
        reset_dependencies()

    assert response.status_code == 200
    body = response.json()
    assert calls["candidate_limit"] == 200
    assert body["count"] == 1
    assert [item["asset_id"] for item in body["items"]] == [102]
    assert body["diagnostics"]["candidate_count"] == 3
    assert body["diagnostics"]["eligible_count"] == 1
    assert body["diagnostics"]["filtered_count"] == 2
    assert body["diagnostics"]["filter_applied"] is True


def test_mobile_reference_search_rejects_reference_without_saved_global_vector(monkeypatch):
    import app.main as main

    async def no_query(*args, **kwargs):
        return None

    monkeypatch.setattr(main.db, "get_reference_search_data", no_query)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references/123e4567-e89b-12d3-a456-426614174000/search",
            json={},
        )
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 409



def test_legacy_vector_search_route_remains_registered():
    from app.main import app

    assert any(
        getattr(route, "path", None) == "/api/search"
        and "POST" in getattr(route, "methods", set())
        for route in app.routes
    )


def jpeg_bytes(width: int = 120, height: int = 160) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), (120, 80, 30)).save(buffer, format="JPEG", quality=70)
    return buffer.getvalue()


def test_telegram_preview_upload_stores_only_valid_small_jpeg(monkeypatch):
    import app.main as main

    events = []
    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    monkeypatch.setattr(main.object_storage, "upload_preview_object", lambda key, content: events.append(("upload", key, content)))

    async def replace_key(pool, asset_id, key):
        events.append(("db", asset_id, key))
        return True, "telegram-previews/27/old.jpg"

    monkeypatch.setattr(main.db, "replace_telegram_asset_preview_key", replace_key)
    monkeypatch.setattr(main.object_storage, "delete_preview_object", lambda key: events.append(("delete", key)))
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.put("/api/assets/27/preview", files={"file": ("preview.jpg", jpeg_bytes(), "image/jpeg")})
    finally:
        client.close()
        reset_dependencies()

    assert response.status_code == 200
    assert response.json()["asset_id"] == 27
    assert response.json()["preview_bytes"] == len(jpeg_bytes())
    assert events[0][0] == "upload"
    assert events[0][1].startswith("telegram-previews/27/")
    assert events[1] == ("db", 27, events[0][1])
    assert len(events) == 2  # Previous preview cleanup is persisted by the DB repository.


def test_telegram_preview_upload_rejects_non_jpeg(monkeypatch):
    import app.main as main
    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.put("/api/assets/27/preview", files={"file": ("preview.png", png_bytes(), "image/png")})
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 415


def test_telegram_preview_upload_rejects_oversized_file(monkeypatch):
    import app.main as main
    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.put("/api/assets/27/preview", files={"file": ("preview.jpg", b"x" * (256 * 1024 + 1), "image/jpeg")})
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 413


def test_telegram_preview_upload_rejects_unknown_asset_and_cleans_object(monkeypatch):
    import app.main as main
    from app import object_storage_cleanup

    async def object_not_referenced(pool, kind, key):
        return False

    monkeypatch.setattr(
        object_storage_cleanup.storage_cleanup, "object_key_is_referenced",
        object_not_referenced,
    )
    deleted = []
    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)
    monkeypatch.setattr(main.object_storage, "upload_preview_object", lambda *args: None)

    async def missing_asset(pool, asset_id, key):
        return False, None

    monkeypatch.setattr(main.db, "replace_telegram_asset_preview_key", missing_asset)
    monkeypatch.setattr(main.object_storage, "delete_preview_object", lambda key: deleted.append(key))
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.put("/api/assets/999/preview", files={"file": ("preview.jpg", jpeg_bytes(), "image/jpeg")})
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 404
    assert len(deleted) == 1
    assert deleted[0].startswith("telegram-previews/999/")


def test_telegram_preview_download_uses_authenticated_private_response(monkeypatch):
    import app.main as main
    monkeypatch.setattr(main.db, "get_telegram_asset_preview_key", lambda *args: _async_value("telegram-previews/27/test.jpg"))
    monkeypatch.setattr(main.object_storage, "download_preview_object", lambda key: (jpeg_bytes(), "image/jpeg"))
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.get("/api/assets/27/preview")
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.content == jpeg_bytes()


def test_ingest_and_preview_routes_are_registered():
    from app.main import app

    routes = {
        (getattr(route, "path", None), tuple(getattr(route, "methods", set())))
        for route in app.routes
    }
    assert ("/api/assets/ingest", ("POST",)) in routes
    assert ("/api/assets/{asset_id}/preview", ("PUT",)) in routes
    assert ("/api/assets/{asset_id}/preview", ("GET",)) in routes


def test_reference_compare_runs_both_registered_models_on_same_scope(monkeypatch):
    import app.main as main

    calls = []

    async def load_query(pool, reference_key, model_key, model_revision, preprocessing_key):
        calls.append(("load", model_key, model_revision, preprocessing_key))
        if model_key == "moda_fashion_distilled_512d_v1":
            return None
        return {
            "query_embedding": [1.0] + [0.0] * 511,
            "query_crop_embeddings": [],
            "query_attributes": {},
            "model_key": model_key,
            "model_revision": model_revision,
            "preprocessing_key": preprocessing_key,
        }

    async def search(pool, query_vector, crop_vectors, chat_ids, model_key, model_revision, preprocessing_key, candidate_limit):
        calls.append(("search", model_key, tuple(chat_ids), candidate_limit))
        return [{
            "asset_id": 99, "asset_key": "tg:-100123:5", "chat_id": "-100123",
            "message_id": "5", "cosine_similarity": 0.91, "crop_similarity": None,
            "attributes_json": {}, "annotation_json": {}, "ranking_score": 0.91,
            "message_url": "https://t.me/c/123/5", "chat_title": "Test group",
        }]

    monkeypatch.setattr(main.db, "get_reference_search_data", load_query)
    monkeypatch.setattr(main.db, "search_assets", search)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references/123e4567-e89b-12d3-a456-426614174000/compare",
            json={"selected_chat_ids": [-100123], "top_k": 25, "search_mode": "exact_visual_match"},
        )
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"ok", "candidate_items", "candidate_count", "scope"}
    assert payload["ok"] is True
    assert payload["candidate_count"] == 1
    assert payload["scope"] == "selected_chats"
    assert len(payload["candidate_items"]) == 1
    assert set(payload["candidate_items"][0]) == {
        "asset_id", "asset_key", "sha256", "mime_type", "width", "height", "byte_size"
    }
    assert payload["candidate_items"][0]["asset_id"] == 99
    assert all(
        model_key in [call[1] for call in calls if call[0] == "load"]
        for model_key in ("fashionclip2_vision_512_v1", "moda_fashion_distilled_512d_v1")
    )
    assert calls.count(("search", "fashionclip2_vision_512_v1", (-100123,), 20)) == 1
    assert not any(call[0] == "search" and call[1] == "moda_fashion_distilled_512d_v1" for call in calls)
    serialized = response.text.lower()
    assert all(secret not in serialized for secret in (
        "fashionclip", "moda", "model_key", "model_revision", "ranking_score", "diagnostics"
    ))


def test_reference_compare_rejects_unknown_search_mode(monkeypatch):
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references/123e4567-e89b-12d3-a456-426614174000/compare",
            json={"search_mode": "invalid"},
        )
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 422




def test_reference_index_coverage_reports_each_registered_model(monkeypatch):
    import app.main as main

    calls = []

    async def load_query(pool, reference_key, model_key, model_revision, preprocessing_key):
        calls.append(("reference", model_key))
        return {
            "query_embedding": [1.0] + [0.0] * 511,
            "query_crop_embeddings": [],
            "query_attributes": {},
            "model_key": model_key,
            "model_revision": "a" * 40 if model_key == "fashionclip2_vision_512_v1" else model_revision,
            "preprocessing_key": preprocessing_key,
        }

    async def coverage(pool, *, model_key, model_revision, preprocessing_key, chat_ids):
        calls.append(("coverage", model_key, tuple(chat_ids)))
        return {
            "candidate_asset_count": 100, "global_indexed_assets": 75,
            "crop_indexed_assets": 20, "deep_attribute_assets": 60,
            "missing_global_assets": 25, "global_coverage_percent": 75.0,
            "crop_coverage_percent": 20.0, "deep_attribute_coverage_percent": 60.0,
            "oldest_message_date": None, "newest_message_date": None,
            "model_key": model_key, "model_revision": model_revision,
            "preprocessing_key": preprocessing_key,
        }

    monkeypatch.setattr(main.db, "get_reference_search_data", load_query)
    monkeypatch.setattr(main.db, "get_search_index_coverage", coverage)
    client = client_with_test_dependencies(monkeypatch)
    try:
        response = client.post(
            "/api/references/123e4567-e89b-12d3-a456-426614174000/coverage",
            json={"selected_chat_ids": [-100123]},
        )
    finally:
        client.close()
        reset_dependencies()
    assert response.status_code == 200
    body = response.json()
    assert len(body["models"]) == 2
    assert all(item["available"] is True for item in body["models"])
    assert all(item["coverage"]["global_coverage_percent"] == 75.0 for item in body["models"])
    assert all(item["coverage"]["candidate_asset_count"] == 100 for item in body["models"])
    assert len([call for call in calls if call[0] == "coverage"]) == 2

