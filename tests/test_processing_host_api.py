from __future__ import annotations

from uuid import uuid4

from fastapi.testclient import TestClient

from app.main import app, get_pool, require_access


def make_client():
    app.dependency_overrides[require_access] = lambda: None
    app.dependency_overrides[get_pool] = lambda: object()
    return TestClient(app)


def reset_client():
    app.dependency_overrides.clear()


def test_laptop_registration_persists_only_token_hash(monkeypatch):
    import app.main as main

    seen = {}

    async def register(pool, token_hash, host_label):
        seen.update(token_hash=token_hash, host_label=host_label)

    monkeypatch.setattr(main.db, "register_processing_host", register)
    token = "ab" * 32
    client = make_client()
    try:
        response = client.post(
            "/api/host/register",
            json={"token": token, "host_label": "Windows laptop"},
        )
    finally:
        client.close()
        reset_client()

    assert response.status_code == 200
    assert seen["token_hash"] == main.hashlib.sha256(token.encode()).hexdigest()
    assert seen["token_hash"] != token
    assert seen["host_label"] == "Windows laptop"


def test_host_only_ingest_rejects_a_phone_without_host_token():
    client = make_client()
    try:
        response = client.post("/api/assets/ingest", json={})
    finally:
        client.close()
        reset_client()

    assert response.status_code == 401


def test_registered_laptop_can_claim_queued_job(monkeypatch):
    import app.main as main

    job_id = uuid4()
    verified = []

    async def verify(pool, token_hash):
        verified.append(token_hash)
        return True

    async def claim(pool):
        return job_id

    async def get_job(pool, requested_id):
        return {"id": str(requested_id), "status": "running", "chats": []}

    monkeypatch.setattr(main.db, "verify_processing_host", verify)
    monkeypatch.setattr(main.db, "claim_next_job", claim)
    monkeypatch.setattr(main.db, "get_job", get_job)
    client = make_client()
    token = "cd" * 32
    try:
        response = client.get(
            "/api/host/next-job",
            headers={"X-Host-Token": token},
        )
    finally:
        client.close()
        reset_client()

    assert response.status_code == 200
    assert response.json()["job"]["id"] == str(job_id)
    assert verified == [main.hashlib.sha256(token.encode()).hexdigest()]


def test_laptop_heartbeat_extends_worker_lease(monkeypatch):
    import app.main as main

    active_job_id = uuid4()
    seen = []

    async def verify(pool, token_hash):
        return True

    async def heartbeat(pool, job_id=None):
        seen.append(job_id)

    monkeypatch.setattr(main.db, "verify_processing_host", verify)
    monkeypatch.setattr(main.db, "heartbeat_processing_host", heartbeat)
    client = make_client()
    try:
        response = client.post(
            "/api/host/heartbeat",
            headers={"X-Host-Token": "ef" * 32},
            json={"active_job_id": str(active_job_id)},
        )
    finally:
        client.close()
        reset_client()

    assert response.status_code == 200
    assert seen == [active_job_id]



def test_legacy_raw_embedding_search_requires_laptop_host_token():
    client = make_client()
    try:
        response = client.post("/api/search", json={})
    finally:
        client.close()
        reset_client()

    assert response.status_code == 401

def test_pause_request_does_not_mark_running_job_paused_until_worker_checkpoint(monkeypatch):
    import app.main as main

    job_id = uuid4()
    calls = []

    async def request_pause(pool, requested_id):
        calls.append(requested_id)
        return {"status": "running", "pause_requested": True}

    monkeypatch.setattr(main.db, "request_job_pause", request_pause)
    client = make_client()
    try:
        response = client.post(f"/api/jobs/{job_id}/pause-request", json={})
    finally:
        client.close()
        reset_client()

    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["pause_requested"] is True
    assert calls == [job_id]


def test_mobile_cannot_mark_job_completed_without_host_token(monkeypatch):
    import app.main as main

    job_id = uuid4()
    client = make_client()
    try:
        response = client.patch(f"/api/jobs/{job_id}/status", json={"status": "completed"})
    finally:
        client.close()
        reset_client()

    assert response.status_code == 403


def test_mobile_can_sync_and_read_shared_telegram_dialogs(monkeypatch):
    import app.main as main

    saved = []

    async def replace_dialogs(pool, items):
        saved[:] = items

    async def list_dialogs(pool):
        return [{"id": "-100123", "title": "Fashion Group", "kind": "group", "username": None, "entityClass": "Channel"}]

    monkeypatch.setattr(main.db, "replace_telegram_dialogs", replace_dialogs)
    monkeypatch.setattr(main.db, "list_telegram_dialogs", list_dialogs)
    client = make_client()
    try:
        put = client.put(
            "/api/telegram/dialogs",
            json={"items": [{"id": -100123, "title": "Fashion Group", "kind": "group", "entityClass": "Channel"}]},
        )
        get = client.get("/api/telegram/dialogs")
    finally:
        client.close()
        reset_client()

    assert put.status_code == 200
    assert put.json()["count"] == 1
    assert saved[0]["id"] == -100123
    assert get.status_code == 200
    assert get.json()["items"][0]["id"] == "-100123"
