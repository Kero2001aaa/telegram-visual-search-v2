from __future__ import annotations

import asyncio
import logging

from app import object_storage_cleanup


def test_cleanup_worker_deletes_unreferenced_object_and_completes_intent(monkeypatch):
    events = []

    async def claim(pool, limit):
        return [{
            "id": 7,
            "object_kind": "preview",
            "object_key": "telegram-previews/17/sample.jpg",
            "attempt_count": 1,
        }]

    async def referenced(pool, kind, key):
        events.append(("reference-check", kind, key))
        return False

    async def complete(pool, cleanup_id):
        events.append(("complete", cleanup_id))

    async def retry(*args):
        raise AssertionError("Unexpected cleanup retry")

    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "claim_due_object_cleanups", claim)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "object_key_is_referenced", referenced)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "complete_object_cleanup", complete)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "retry_object_cleanup", retry)
    monkeypatch.setattr(
        object_storage_cleanup.object_storage,
        "delete_preview_object",
        lambda key: events.append(("delete", key)),
    )

    result = asyncio.run(object_storage_cleanup.process_pending_object_cleanup_once(
        object(), logging.getLogger("cleanup-test")
    ))

    assert result == {"claimed": 1, "deleted": 1, "skipped": 0, "failed": 0}
    assert events == [
        ("reference-check", "preview", "telegram-previews/17/sample.jpg"),
        ("delete", "telegram-previews/17/sample.jpg"),
        ("complete", 7),
    ]


def test_cleanup_worker_keeps_referenced_object_and_cancels_stale_intent(monkeypatch):
    events = []

    async def claim(pool, limit):
        return [{
            "id": 8,
            "object_kind": "reference",
            "object_key": "references/abc/image.jpg",
            "attempt_count": 1,
        }]

    async def referenced(pool, kind, key):
        return True

    async def complete(pool, cleanup_id):
        events.append(("complete", cleanup_id))

    async def retry(*args):
        raise AssertionError("Unexpected cleanup retry")

    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "claim_due_object_cleanups", claim)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "object_key_is_referenced", referenced)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "complete_object_cleanup", complete)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "retry_object_cleanup", retry)
    monkeypatch.setattr(
        object_storage_cleanup.object_storage,
        "delete_reference_object",
        lambda key: events.append(("delete", key)),
    )

    result = asyncio.run(object_storage_cleanup.process_pending_object_cleanup_once(
        object(), logging.getLogger("cleanup-test")
    ))

    assert result == {"claimed": 1, "deleted": 0, "skipped": 1, "failed": 0}
    assert events == [("complete", 8)]


def test_cleanup_worker_persists_retry_after_object_storage_failure(monkeypatch):
    events = []

    async def claim(pool, limit):
        return [{
            "id": 9,
            "object_kind": "preview",
            "object_key": "telegram-previews/19/failure.jpg",
            "attempt_count": 3,
        }]

    async def referenced(pool, kind, key):
        return False

    async def complete(pool, cleanup_id):
        raise AssertionError("Failed deletion must not complete its intent")

    async def retry(pool, cleanup_id, attempts, error_type):
        events.append(("retry", cleanup_id, attempts, error_type))

    def fail_delete(key):
        raise TimeoutError("simulated object storage outage")

    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "claim_due_object_cleanups", claim)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "object_key_is_referenced", referenced)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "complete_object_cleanup", complete)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "retry_object_cleanup", retry)
    monkeypatch.setattr(object_storage_cleanup.object_storage, "delete_preview_object", fail_delete)

    result = asyncio.run(object_storage_cleanup.process_pending_object_cleanup_once(
        object(), logging.getLogger("cleanup-test")
    ))

    assert result == {"claimed": 1, "deleted": 0, "skipped": 0, "failed": 1}
    assert events == [("retry", 9, 3, "TimeoutError")]



def test_discard_uncommitted_object_keeps_object_that_database_references(monkeypatch):
    events = []

    async def referenced(pool, kind, key):
        events.append(("reference-check", kind, key))
        return True

    async def enqueue(*args):
        events.append(("enqueue",) + args[1:])

    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "object_key_is_referenced", referenced)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "enqueue_object_cleanup", enqueue)
    monkeypatch.setattr(
        object_storage_cleanup.object_storage,
        "delete_reference_object",
        lambda key: events.append(("delete", key)),
    )

    asyncio.run(object_storage_cleanup.discard_uncommitted_object(
        object(), "reference", "references/uuid/image.jpg",
        logging.getLogger("cleanup-test"),
    ))

    assert events == [("reference-check", "reference", "references/uuid/image.jpg")]


def test_discard_uncommitted_object_defers_when_database_reference_check_fails(monkeypatch):
    events = []

    async def reference_check(*args):
        raise TimeoutError("database unavailable")

    async def enqueue(pool, kind, key):
        events.append(("enqueue", kind, key))

    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "object_key_is_referenced", reference_check)
    monkeypatch.setattr(object_storage_cleanup.storage_cleanup, "enqueue_object_cleanup", enqueue)
    monkeypatch.setattr(
        object_storage_cleanup.object_storage,
        "delete_reference_object",
        lambda key: events.append(("delete", key)),
    )

    asyncio.run(object_storage_cleanup.discard_uncommitted_object(
        object(), "reference", "references/uuid/image.jpg",
        logging.getLogger("cleanup-test"),
    ))

    assert events == [("enqueue", "reference", "references/uuid/image.jpg")]
