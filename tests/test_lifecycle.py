import asyncio
from types import SimpleNamespace

from app.lifecycle import process_storage_cleanup_batch


class FakeCleanupDB:
    def __init__(self, items, referenced=()):
        self.items = items
        self.referenced = set(referenced)
        self.completed = []
        self.retried = []

    async def claim_storage_cleanup_items(self, pool, *, limit, lease_seconds):
        assert limit == 10
        assert lease_seconds == 120
        return self.items

    async def storage_object_is_referenced(self, pool, kind, key):
        return key in self.referenced

    async def process_storage_cleanup_item(self, pool, cleanup_id, delete_object_async):
        item = next(item for item in self.items if int(item["id"]) == cleanup_id)
        kind, key = item["object_kind"], item["object_key"]
        if key not in self.referenced:
            await delete_object_async(kind, key)
        self.completed.append(cleanup_id)
        return True

    async def complete_storage_cleanup(self, pool, cleanup_id):
        self.completed.append(cleanup_id)
        return True

    async def retry_storage_cleanup(self, pool, cleanup_id, error_kind):
        self.retried.append((cleanup_id, error_kind))
        return True


class FakeLogger:
    def __init__(self):
        self.warnings = []
        self.exceptions = []

    def warning(self, *args):
        self.warnings.append(args)

    def exception(self, *args):
        self.exceptions.append(args)


def test_cleanup_batch_deletes_only_unreferenced_objects_and_completes_claims():
    items = [
        {"id": 1, "object_kind": "reference", "object_key": "references/old.png"},
        {"id": 2, "object_kind": "telegram_preview", "object_key": "telegram-previews/2/old.jpg"},
        {"id": 3, "object_kind": "reference", "object_key": "references/still-used.png"},
    ]
    db = FakeCleanupDB(items, referenced={"references/still-used.png"})
    deleted = []
    storage = SimpleNamespace(
        delete_reference_object=lambda key: deleted.append(("reference", key)),
        delete_preview_object=lambda key: deleted.append(("telegram_preview", key)),
    )
    logger = FakeLogger()

    processed = asyncio.run(
        process_storage_cleanup_batch(object(), db, storage, logger, batch_size=10)
    )

    assert processed == 3
    assert deleted == [
        ("reference", "references/old.png"),
        ("telegram_preview", "telegram-previews/2/old.jpg"),
    ]
    assert db.completed == [1, 2, 3]
    assert db.retried == []
    assert logger.warnings == []


def test_cleanup_batch_retries_storage_failures_without_losing_the_outbox_item():
    items = [{"id": 7, "object_kind": "telegram_preview", "object_key": "preview/fail.jpg"}]
    db = FakeCleanupDB(items)

    def fail_delete(_key):
        raise OSError("storage endpoint and credentials must not be persisted")

    storage = SimpleNamespace(
        delete_reference_object=lambda _key: None,
        delete_preview_object=fail_delete,
    )
    logger = FakeLogger()

    processed = asyncio.run(
        process_storage_cleanup_batch(object(), db, storage, logger)
    )

    assert processed == 0
    assert db.completed == []
    assert db.retried == [(7, "OSError")]
    assert len(logger.warnings) == 1
    assert "OSError" in logger.warnings[0]
    assert "credentials" not in repr(db.retried)


def test_cleanup_batch_retries_unknown_object_kinds_instead_of_dropping_them():
    items = [{"id": 8, "object_kind": "unsupported", "object_key": "unknown/object"}]
    db = FakeCleanupDB(items)
    storage = SimpleNamespace()
    logger = FakeLogger()

    processed = asyncio.run(
        process_storage_cleanup_batch(object(), db, storage, logger)
    )

    assert processed == 0
    assert db.completed == []
    assert db.retried == [(8, "ValueError")]
