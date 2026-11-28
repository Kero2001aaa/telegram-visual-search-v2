from __future__ import annotations

import asyncio

from app import db


class _AsyncContext:
    def __init__(self, value):
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _Transaction:
    def __init__(self, connection):
        self.connection = connection

    async def __aenter__(self):
        self.connection.transactions_entered += 1
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.connection.transactions_exited += 1
        return False


class _Connection:
    def __init__(self):
        self.transactions_entered = 0
        self.transactions_exited = 0
        self.fetchrow_calls = []
        self.execute_calls = []

    def transaction(self):
        return _Transaction(self)

    async def fetchrow(self, query, *args):
        self.fetchrow_calls.append((query, args))
        return {"id": 42}

    async def execute(self, query, *args):
        self.execute_calls.append((query, args))
        return "DELETE 0"


class _Pool:
    def __init__(self, connection):
        self.connection = connection
        self.acquisitions = 0

    def acquire(self):
        self.acquisitions += 1
        return _AsyncContext(self.connection)


def test_upsert_asset_replaces_old_crop_vectors_for_same_model():
    connection = _Connection()
    payload = {
        "asset_key": "tg:-100123:42",
        "source_type": "telegram_message",
        "chat_id": -100123,
        "message_id": 42,
        "embeddings": [{
            "model_key": "fashionclip2_vision_512_v1",
            "model_revision": "main",
            "preprocessing_key": "fashionclip224_center_v1",
            "embedding_kind": "global",
            "crop_index": -1,
            "vector": [1.0] + [0.0] * 511,
        }],
    }
    result = asyncio.run(db._upsert_asset_on_connection(connection, payload))
    assert result == 42
    assert "WHERE visual_assets.source_type=EXCLUDED.source_type" in connection.fetchrow_calls[0][0]
    deletes = [query for query, _ in connection.execute_calls if "DELETE FROM visual_asset_embeddings" in query]
    inserts = [query for query, _ in connection.execute_calls if "INSERT INTO visual_asset_embeddings" in query]
    assert len(deletes) == 1
    assert len(inserts) == 1


def test_batch_upsert_uses_one_connection_and_one_transaction(monkeypatch):
    connection = _Connection()
    pool = _Pool(connection)
    seen = []

    async def fake_upsert(conn, payload):
        assert conn is connection
        seen.append(payload["asset_key"])
        return len(seen) + 100

    monkeypatch.setattr(db, "_upsert_asset_on_connection", fake_upsert)
    payloads = [{"asset_key": f"tg:-100123:{idx}"} for idx in range(3)]
    ids = asyncio.run(db.upsert_assets_batch(pool, payloads))
    assert ids == [101, 102, 103]
    assert seen == [item["asset_key"] for item in payloads]
    assert pool.acquisitions == 1
    assert connection.transactions_entered == 1
    assert connection.transactions_exited == 1
