from __future__ import annotations

from io import BytesIO
from uuid import UUID

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app, get_pool, require_access


def png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (12, 9), (30, 80, 120)).save(buffer, format="PNG")
    return buffer.getvalue()


def client_with_test_dependencies():
    app.dependency_overrides[require_access] = lambda: None
    app.dependency_overrides[get_pool] = lambda: object()
    return TestClient(app)


def reset_dependencies():
    app.dependency_overrides.clear()


def test_reference_upload_stores_valid_image_and_returns_shared_metadata(monkeypatch):
    import app.main as main

    saved = {}
    monkeypatch.setattr(main.object_storage, "is_configured", lambda: True)

    def upload(key, content, content_type):
        saved.update(key=key, content=content, content_type=content_type)

    monkeypatch.setattr(main.object_storage, "upload_reference_object", upload)
    async def create_reference_asset(*args, **kwargs):
        return 27

    monkeypatch.setattr(main.db, "create_reference_asset", create_reference_asset)
    client = client_with_test_dependencies()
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
    client = client_with_test_dependencies()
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
    client = client_with_test_dependencies()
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
    client = client_with_test_dependencies()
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
    client = client_with_test_dependencies()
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
