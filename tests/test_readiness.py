import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.routers import core


class FakePool:
    def __init__(self, value=1, error=None):
        self.value = value
        self.error = error
        self.calls = 0

    async def fetchval(self, query):
        self.calls += 1
        assert query == "SELECT 1"
        if self.error:
            raise self.error
        return self.value


def request_with_pool(pool):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db_pool=pool)))


def test_health_is_liveness_only_and_does_not_require_database():
    pool = FakePool(error=RuntimeError("database offline"))
    response = asyncio.run(core.health(request_with_pool(pool)))
    assert response["ok"] is True
    assert response["service"] == "telegram-visual-search"
    assert pool.calls == 0


def test_readiness_reports_optional_storage_degradation(monkeypatch):
    pool = FakePool()
    monkeypatch.setattr(core.object_storage, "is_configured", lambda: False)

    response = asyncio.run(core.readiness(request_with_pool(pool)))

    assert response["ok"] is True
    assert response["ready"] is True
    assert response["database"] == {"ready": True}
    assert response["object_storage"] == {
        "configured": False,
        "ready": None,
        "required_for": ["reference_image_uploads", "telegram_result_previews"],
    }
    assert response["degraded"] is True
    assert set(response["degraded_features"]) == {
        "reference_image_uploads", "telegram_result_previews"
    }


def test_readiness_probes_configured_object_storage(monkeypatch):
    pool = FakePool()
    calls = []
    monkeypatch.setattr(core.object_storage, "is_configured", lambda: True)
    monkeypatch.setattr(core.object_storage, "check_bucket", lambda: calls.append("head_bucket") or True)

    response = asyncio.run(core.readiness(request_with_pool(pool)))

    assert calls == ["head_bucket"]
    assert response["ready"] is True
    assert response["degraded"] is False
    assert response["object_storage"]["configured"] is True
    assert response["object_storage"]["ready"] is True


def test_readiness_fails_when_configured_storage_is_unreachable(monkeypatch):
    pool = FakePool()
    monkeypatch.setattr(core.object_storage, "is_configured", lambda: True)
    monkeypatch.setattr(
        core.object_storage, "check_bucket",
        lambda: (_ for _ in ()).throw(TimeoutError("sensitive endpoint detail")),
    )

    with pytest.raises(HTTPException) as captured:
        asyncio.run(core.readiness(request_with_pool(pool)))

    assert captured.value.status_code == 503
    assert captured.value.detail["database"]["ready"] is True
    assert captured.value.detail["object_storage"] == {"configured": True, "ready": False}
    assert "sensitive endpoint detail" not in repr(captured.value.detail)


def test_readiness_fails_when_database_is_unavailable(monkeypatch):
    pool = FakePool(error=ConnectionError("database offline"))
    monkeypatch.setattr(core.object_storage, "is_configured", lambda: False)

    with pytest.raises(HTTPException) as captured:
        asyncio.run(core.readiness(request_with_pool(pool)))

    assert captured.value.status_code == 503
    assert captured.value.detail["database"]["ready"] is False
    assert captured.value.detail["object_storage"]["configured"] is False


def test_readiness_fails_when_database_pool_is_missing(monkeypatch):
    monkeypatch.setattr(core.object_storage, "is_configured", lambda: False)

    with pytest.raises(HTTPException) as captured:
        asyncio.run(core.readiness(request_with_pool(None)))

    assert captured.value.status_code == 503
    assert captured.value.detail["database"]["ready"] is False


def test_object_storage_check_bucket_uses_head_bucket(monkeypatch):
    from app import object_storage

    class FakeS3:
        def __init__(self):
            self.calls = []

        def head_bucket(self, **kwargs):
            self.calls.append(kwargs)
            return {"ResponseMetadata": {"HTTPStatusCode": 200}}

    fake = FakeS3()
    monkeypatch.setattr(object_storage, "_client", lambda: fake)
    assert object_storage.check_bucket() is True
    assert fake.calls == [{"Bucket": object_storage._bucket()}]


def test_object_storage_check_bucket_propagates_provider_failure(monkeypatch):
    from app import object_storage

    class FakeS3:
        def head_bucket(self, **kwargs):
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(object_storage, "_client", lambda: FakeS3())
    with pytest.raises(RuntimeError, match="provider unavailable"):
        object_storage.check_bucket()
