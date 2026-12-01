from __future__ import annotations

from fastapi.routing import APIRoute

from app import db
from app.main import (
    Access,
    BatchIngestBody,
    HostToken,
    Pool,
    SearchBody,
    app,
    get_pool,
    require_access,
    require_processing_host,
)
from app.routers import assets, core, evaluation, hosts, jobs, references, search, telegram
from app.schemas import FeedbackBody, ReferenceBlindReviewBody, ReferenceCompareBody


def test_main_app_composes_the_resource_routers():
    expected = {
        ("GET", "/health"),
        ("GET", "/ready"),
        ("GET", "/"),
        ("POST", "/api/auth/unlock"),
        ("POST", "/api/auth/lock"),
        ("GET", "/api/state"),
        ("GET", "/api/references"),
        ("POST", "/api/references"),
        ("POST", "/api/references/{reference_key}/search"),
        ("POST", "/api/references/{reference_key}/compare"),
        ("POST", "/api/references/{reference_key}/blind-review"),
        ("POST", "/api/references/{reference_key}/coverage"),
        ("PUT", "/api/assets/{asset_id}/preview"),
        ("POST", "/api/assets/ingest"),
        ("POST", "/api/assets/ingest-batch"),
        ("POST", "/api/search"),
        ("POST", "/api/jobs"),
        ("GET", "/api/jobs/{job_id}"),
        ("POST", "/api/host/register"),
        ("POST", "/api/host/heartbeat"),
        ("PUT", "/api/telegram/dialogs"),
        ("DELETE", "/api/telegram/chats/{chat_id}/indexed-assets"),
        ("POST", "/api/evaluation/sessions"),
        ("GET", "/api/evaluation/export"),
        ("POST", "/api/feedback"),
        ("GET", "/api/models"),
        ("GET", "/api/models/moda/manifest"),
        ("GET", "/api/models/moda/onnx"),
    }
    actual = {
        (method, route.path)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert expected <= actual


def test_router_modules_and_legacy_main_exports_remain_importable():
    assert all(hasattr(module, "router") for module in (
        assets, core, evaluation, hosts, jobs, references, search, telegram
    ))
    assert BatchIngestBody.__name__ == "BatchIngestBody"
    assert SearchBody.__name__ == "SearchBody"
    assert ReferenceCompareBody.__name__ == "ReferenceCompareBody"
    assert ReferenceBlindReviewBody.__name__ == "ReferenceBlindReviewBody"
    assert FeedbackBody.__name__ == "FeedbackBody"
    assert callable(get_pool)
    assert callable(require_access)
    assert callable(require_processing_host)
    assert Access is not None and Pool is not None and HostToken is not None


def test_router_dependencies_share_the_legacy_database_module():
    assert core.db is db
    assert references.db is db
    assert assets.db is db
    assert jobs.db is db
    assert evaluation.db is db
