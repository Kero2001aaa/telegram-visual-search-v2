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
        self.fetchval_calls = []
        self.fetch_calls = []
        self.fetch_rows = []
        self.execute_calls = []
        self.reference_storage_key = None
        self.preview_asset_exists = True
        self.preview_storage_key = None

    def transaction(self):
        return _Transaction(self)

    async def fetchrow(self, query, *args):
        self.fetchrow_calls.append((query, args))
        if "preview_storage_key" in query:
            if not self.preview_asset_exists:
                return None
            return {"preview_storage_key": self.preview_storage_key}
        return {"id": 42}

    async def fetchval(self, query, *args):
        self.fetchval_calls.append((query, args))
        return self.reference_storage_key

    async def fetch(self, query, *args):
        self.fetch_calls.append((query, args))
        return self.fetch_rows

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



def test_fast_reingest_preserves_existing_annotations_attributes_and_crop_vectors():
    connection = _Connection()
    payload = {
        "asset_key": "tg:-100123:43",
        "source_type": "telegram_message",
        "chat_id": -100123,
        "message_id": 43,
        "annotation": {"state": "embedding_only", "crop_embeddings": []},
        "attributes": {"colors": [], "cuts": [], "annotation_state": "not_yet_analyzed"},
        "preserve_existing_enrichment": True,
        "embeddings": [{
            "model_key": "fashionclip2_vision_512_v1",
            "model_revision": "main",
            "preprocessing_key": "fashionclip224_center_v1",
            "embedding_kind": "global",
            "crop_index": -1,
            "vector": [1.0] + [0.0] * 511,
        }],
    }

    assert asyncio.run(db._upsert_asset_on_connection(connection, payload)) == 42

    upsert_sql, upsert_args = connection.fetchrow_calls[0]
    assert "CASE WHEN $18 THEN visual_assets.annotation_json" in upsert_sql
    assert "CASE WHEN $18 THEN visual_assets.attributes_json" in upsert_sql
    assert upsert_args[17] is True
    deletes = [query for query, _ in connection.execute_calls if "DELETE FROM visual_asset_embeddings" in query]
    inserts = [query for query, _ in connection.execute_calls if "INSERT INTO visual_asset_embeddings" in query]
    assert deletes == []
    assert len(inserts) == 1


def test_legacy_fast_payload_without_flag_preserves_previous_enrichment():
    connection = _Connection()
    payload = {
        "asset_key": "tg:-100123:44",
        "source_type": "telegram_message",
        "chat_id": -100123,
        "message_id": 44,
        "annotation": {"state": "embedding_only", "crop_embeddings": []},
        "attributes": {"annotation_state": "not_yet_analyzed", "colors": []},
        "embeddings": [{
            "model_key": "fashionclip2_vision_512_v1",
            "model_revision": "main",
            "preprocessing_key": "fashionclip224_center_v1",
            "embedding_kind": "global",
            "crop_index": -1,
            "vector": [1.0] + [0.0] * 511,
        }],
    }

    assert asyncio.run(db._upsert_asset_on_connection(connection, payload)) == 42
    sql, args = connection.fetchrow_calls[0]
    assert "CASE WHEN $18 THEN visual_assets.annotation_json" in sql
    assert "CASE WHEN $18 THEN visual_assets.attributes_json" in sql
    assert args[17] is True
    assert not [query for query, _ in connection.execute_calls if "DELETE FROM visual_asset_embeddings" in query]


def test_reference_embedding_remains_indexed_when_deep_analysis_fails():
    connection = _Connection()
    payload = {
        "asset_key": "ref:123e4567-e89b-12d3-a456-426614174000",
        "source_type": "reference",
        "reference_key": "123e4567-e89b-12d3-a456-426614174000",
        "annotation": {
            "analysis_error": "Florence-2 runtime could not initialize",
            "attributes": {"annotation_state": "embedding_only_analysis_failed"},
        },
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
    upsert_sql = connection.fetchrow_calls[0][0]
    assert "THEN 'failed'" in upsert_sql
    assert "EXCLUDED.annotation_json->>'analysis_error'" in upsert_sql
    assert "THEN 'ready'" in upsert_sql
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



def test_reference_embedding_ingest_requires_locked_shared_storage_record():
    connection = _Connection()
    pool = _Pool(connection)
    payload = {
        "source_type": "reference",
        "asset_key": "ref:123e4567-e89b-12d3-a456-426614174000",
        "reference_key": "123e4567-e89b-12d3-a456-426614174000",
        "embeddings": [{
            "model_key": "fashionclip2_vision_512_v1",
            "model_revision": "main",
            "preprocessing_key": "fashionclip224_center_v1",
            "embedding_kind": "global",
            "crop_index": -1,
            "vector": [1.0] + [0.0] * 511,
        }],
    }

    try:
        asyncio.run(db.upsert_asset_and_embeddings(pool, payload))
    except ValueError as error:
        assert "uploaded to shared storage" in str(error)
    else:
        raise AssertionError("Reference without a stored original must not be indexed")

    assert len(connection.fetchval_calls) == 1
    assert "FOR UPDATE" in connection.fetchval_calls[0][0]
    assert connection.fetchrow_calls == []
    assert connection.transactions_entered == 1
    assert connection.transactions_exited == 1



def test_reference_search_loads_saved_global_and_crop_vectors_for_one_model():
    connection = _Connection()
    pool = _Pool(connection)
    connection.fetch_rows = [
        {
            "asset_id": 7, "storage_key": "references/one/a.png", "analysis_status": "ready",
            "attributes_json": '{"garment_categories":["dress"]}',
            "model_revision": "main", "embedding_kind": "global", "crop_index": -1,
            "vector_text": "[" + ",".join(["1"] + ["0"] * 511) + "]",
        },
        {
            "asset_id": 7, "storage_key": "references/one/a.png", "analysis_status": "ready",
            "attributes_json": '{"garment_categories":["dress"]}',
            "model_revision": "main", "embedding_kind": "region_crop", "crop_index": 0,
            "vector_text": "[" + ",".join(["0", "1"] + ["0"] * 510) + "]",
        },
    ]
    result = asyncio.run(db.get_reference_search_data(
        pool, "123e4567-e89b-12d3-a456-426614174000",
        "fashionclip2_vision_512_v1", "main", "fashionclip224_center_v1",
    ))
    assert result["asset_id"] == 7
    assert len(result["query_embedding"]) == 512
    assert len(result["query_crop_embeddings"]) == 1
    assert result["query_attributes"]["garment_categories"] == ["dress"]
    query, args = connection.fetch_calls[0]
    assert "a.storage_key IS NOT NULL" in query
    assert "AND a.analysis_status" not in query
    assert "e.model_key=$2" in query
    assert args[1] == "fashionclip2_vision_512_v1"
    assert args[2] == "main"


def test_reference_search_selects_latest_persisted_revision_when_unspecified():
    connection = _Connection()
    connection.fetch_rows = [{
        "asset_id": 7, "storage_key": "references/one/a.png", "analysis_status": "ready",
        "attributes_json": '{"garment_categories":["dress"]}',
        "model_revision": "0123456789abcdef0123456789abcdef01234567",
        "embedding_kind": "global", "crop_index": -1,
        "vector_text": "[" + ",".join(["1"] + ["0"] * 511) + "]",
    }]
    result = asyncio.run(db.get_reference_search_data(
        _Pool(connection), "123e4567-e89b-12d3-a456-426614174000",
        "fashionclip2_vision_512_v1", None, "fashionclip224_center_v1",
    ))
    assert result["model_revision"] == "0123456789abcdef0123456789abcdef01234567"
    query, args = connection.fetch_calls[0]
    assert "COALESCE(" in query
    assert "latest.model_revision" in query
    assert args[2] is None


def test_reference_search_requires_global_embedding():
    connection = _Connection()
    connection.fetch_rows = [{
        "asset_id": 7, "storage_key": "references/one/a.png", "analysis_status": "ready",
        "attributes_json": "{}", "embedding_kind": "region_crop", "crop_index": 0,
        "vector_text": "[" + ",".join(["1"] + ["0"] * 511) + "]",
    }]
    result = asyncio.run(db.get_reference_search_data(
        _Pool(connection), "123e4567-e89b-12d3-a456-426614174000",
        "fashionclip2_vision_512_v1", "main", "fashionclip224_center_v1",
    ))
    assert result is None


def test_empty_chat_filter_searches_all_indexed_telegram_assets():
    connection = _Connection()
    pool = _Pool(connection)
    asyncio.run(db.search_assets(
        pool, [1.0] + [0.0] * 511, [], [],
        "fashionclip2_vision_512_v1", "main", "fashionclip224_center_v1", 25,
    ))
    query, args = connection.fetch_calls[0]
    assert "cardinality($5::bigint[]) = 0" in query
    assert args[4] == []
    assert pool.acquisitions == 1


def test_replace_telegram_preview_key_locks_asset_and_returns_old_key():
    connection = _Connection()
    connection.preview_storage_key = "telegram-previews/42/old.jpg"
    pool = _Pool(connection)
    result = asyncio.run(db.replace_telegram_asset_preview_key(pool, 42, "telegram-previews/42/new.jpg"))
    assert result == (True, "telegram-previews/42/old.jpg")
    select_sql, select_args = connection.fetchrow_calls[0]
    assert "source_type='telegram_message'" in select_sql
    assert "FOR UPDATE" in select_sql
    assert select_args == (42,)
    update_sql, update_args = connection.execute_calls[0]
    assert "SET preview_storage_key=$2" in update_sql
    assert update_args == (42, "telegram-previews/42/new.jpg")
    assert connection.transactions_entered == 1
    assert connection.transactions_exited == 1


def test_replace_telegram_preview_key_rejects_missing_asset():
    connection = _Connection()
    connection.preview_asset_exists = False
    pool = _Pool(connection)
    result = asyncio.run(db.replace_telegram_asset_preview_key(pool, 999, "telegram-previews/999/new.jpg"))
    assert result == (False, None)
    assert connection.execute_calls == []
def test_reference_list_returns_per_model_vectors_and_saved_safety_analysis():
    connection = _Connection()
    connection.fetch_rows = [{
        "id": "123e4567-e89b-12d3-a456-426614174000",
        "name": "reference.jpg",
        "analysis_status": "processing",
        "analysis_updated_at": "2026-11-29T00:00:00+00:00",
        "embedding_ready": True,
        "embedding_models": ["fashionclip2_vision_512_v1", "moda_fashion_distilled_512d_v1"],
        "safety_analysis": {"classification": "SFW", "scores": {"NSFL": 0.01, "NSFW": 0.02, "SFW": 0.97}},
    }]
    result = asyncio.run(db.list_reference_assets(_Pool(connection)))
    assert result[0]["embedding_models"] == [
        "fashionclip2_vision_512_v1", "moda_fashion_distilled_512d_v1"
    ]
    assert result[0]["safety_analysis"]["classification"] == "SFW"
    assert result[0]["analysis_status"] == "processing"
    assert result[0]["analysis_updated_at"] == "2026-11-29T00:00:00+00:00"
    query, _ = connection.fetch_calls[0]
    assert "attributes_json->'safety_analysis' AS safety_analysis" in query
    assert "attributes_json->'target_audience_analysis' AS target_audience_analysis" in query
    assert "a.analysis_updated_at" in query


