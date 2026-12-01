from __future__ import annotations

from typing import Any
from uuid import UUID
import hashlib
import json
import math

from .common import asyncpg, _json_object, _parse_vector, vector_literal
from .storage_cleanup import cancel_staged_storage_cleanup, enqueue_storage_cleanup
from ..core.ranking import merge_attribute_payloads


MAX_CROP_VECTOR_FETCH = 12_000


def _next_crop_vector_fetch_limit(
    current_limit: int,
    *,
    fetched_vector_count: int,
    unique_asset_count: int,
    target_asset_count: int,
    max_limit: int = MAX_CROP_VECTOR_FETCH,
) -> int | None:
    """Double the ANN crop-vector window only while it is full but under-diverse."""
    if min(current_limit, target_asset_count, max_limit) <= 0:
        raise ValueError("Crop retrieval limits must be positive integers.")
    if min(fetched_vector_count, unique_asset_count) < 0:
        raise ValueError("Crop retrieval counts cannot be negative.")
    if unique_asset_count >= target_asset_count:
        return None
    if fetched_vector_count < current_limit or current_limit >= max_limit:
        return None
    return min(max_limit, current_limit * 2)

async def get_reference_search_data(
    pool: asyncpg.Pool,
    reference_key: str,
    model_key: str,
    model_revision: str | None,
    preprocessing_key: str,
) -> dict[str, Any] | None:
    """Load one reference revision; None selects its newest persisted global-vector revision."""
    async with pool.acquire() as connection:
        rows = await connection.fetch(
            """SELECT a.id AS asset_id, a.storage_key, a.analysis_status, a.sha256,
                      a.annotation_json, a.attributes_json,
                      e.model_revision, e.embedding_kind, e.crop_index, e.embedding::text AS vector_text
               FROM visual_assets a
               JOIN visual_asset_embeddings e ON e.asset_id=a.id
               WHERE a.source_type='reference' AND a.reference_key=$1
                 AND a.storage_key IS NOT NULL
                 AND e.model_key=$2
                 AND e.model_revision = COALESCE(
                     $3::text,
                     (SELECT latest.model_revision
                      FROM visual_asset_embeddings latest
                      WHERE latest.asset_id=a.id AND latest.model_key=$2
                        AND latest.preprocessing_key=$4 AND latest.embedding_kind='global'
                      ORDER BY latest.created_at DESC, latest.model_revision DESC
                      LIMIT 1)
                 )
                 AND e.preprocessing_key=$4
               ORDER BY CASE WHEN e.embedding_kind='global' THEN 0 ELSE 1 END,
                        e.crop_index
               LIMIT 7""",
            reference_key, model_key, model_revision, preprocessing_key,
        )
    if not rows:
        return None
    global_vector = None
    crop_vectors: list[list[float]] = []
    asset_id = None
    selected_revision = None
    attributes: dict[str, Any] = {}
    for row in rows:
        item = dict(row)
        asset_id = int(item["asset_id"])
        attributes = merge_attribute_payloads(
            _json_object(item.get("attributes_json")),
            _json_object(item.get("annotation_json")),
        )
        vector = _parse_vector(item["vector_text"])
        if item["embedding_kind"] == "global":
            global_vector = vector
            selected_revision = str(item["model_revision"])
        else:
            crop_vectors.append(vector)
    if global_vector is None or selected_revision is None:
        return None
    return {
        "asset_id": asset_id,
        "sha256": str(dict(rows[0]).get("sha256") or ""),
        "query_embedding": global_vector,
        "query_crop_embeddings": crop_vectors[:6],
        "query_attributes": attributes,
        "model_key": model_key,
        "model_revision": selected_revision,
        "preprocessing_key": preprocessing_key,
    }


def _should_preserve_existing_enrichment(payload: dict[str, Any]) -> bool:
    if payload.get("preserve_existing_enrichment") is True:
        return True
    if payload.get("source_type") != "telegram_message":
        return False

    annotation = payload.get("annotation")
    attributes = payload.get("attributes")
    if not isinstance(annotation, dict):
        annotation = {}
    if not isinstance(attributes, dict):
        attributes = {}
    annotation_attributes = annotation.get("attributes")
    if not isinstance(annotation_attributes, dict):
        annotation_attributes = {}

    # Older cached clients do not send the explicit preserve flag. Recognize only
    # the scanner's established partial states, not arbitrary empty payloads.
    return (
        annotation.get("state") == "embedding_only"
        or attributes.get("annotation_state") == "deep_analysis_failed"
        or annotation_attributes.get("annotation_state") == "deep_analysis_failed"
    )


async def _upsert_asset_on_connection(connection: Any, payload: dict[str, Any]) -> int:
    preserve_existing_enrichment = _should_preserve_existing_enrichment(payload)
    asset_key = payload["asset_key"]
    row = await connection.fetchrow(
        """INSERT INTO visual_assets (
            asset_key, source_type, reference_key, chat_id, message_id, chat_title,
            message_date, message_url, message_caption, mime_type, width, height,
            byte_size, sha256, perceptual_hash, annotation_json, attributes_json
        ) VALUES (
            $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16::jsonb,$17::jsonb
        )
        ON CONFLICT (asset_key) DO UPDATE SET
            chat_title=COALESCE(EXCLUDED.chat_title, visual_assets.chat_title),
            message_date=COALESCE(EXCLUDED.message_date, visual_assets.message_date),
            message_url=COALESCE(EXCLUDED.message_url, visual_assets.message_url),
            message_caption=EXCLUDED.message_caption,
            mime_type=COALESCE(EXCLUDED.mime_type, visual_assets.mime_type),
            width=COALESCE(EXCLUDED.width, visual_assets.width),
            height=COALESCE(EXCLUDED.height, visual_assets.height),
            byte_size=COALESCE(EXCLUDED.byte_size, visual_assets.byte_size),
            sha256=COALESCE(EXCLUDED.sha256, visual_assets.sha256),
            perceptual_hash=COALESCE(EXCLUDED.perceptual_hash, visual_assets.perceptual_hash),
            annotation_json=CASE WHEN $18 THEN visual_assets.annotation_json ||
                                 jsonb_strip_nulls(jsonb_build_object(
                                     'scan_pipeline_performance_ms', EXCLUDED.annotation_json->'scan_pipeline_performance_ms',
                                     'safety_analysis', EXCLUDED.annotation_json->'safety_analysis',
                                     'last_partial_analysis_error', COALESCE(EXCLUDED.annotation_json->>'analysis_error', EXCLUDED.annotation_json->'attributes'->>'analysis_error')
                                 ))
                                 ELSE (visual_assets.annotation_json - 'analysis_error') || EXCLUDED.annotation_json END,
            attributes_json=CASE WHEN $18 THEN visual_assets.attributes_json ||
                                 jsonb_strip_nulls(jsonb_build_object(
                                     'safety_analysis', EXCLUDED.attributes_json->'safety_analysis'
                                 ))
                                 ELSE visual_assets.attributes_json || EXCLUDED.attributes_json END,
            analysis_status=CASE
                WHEN EXCLUDED.source_type='reference'
                  AND NULLIF(EXCLUDED.annotation_json->>'analysis_error','') IS NOT NULL THEN 'failed'
                WHEN EXCLUDED.source_type='reference' THEN 'ready'
                ELSE visual_assets.analysis_status
            END,
            analysis_error=CASE
                WHEN EXCLUDED.source_type='reference'
                  THEN NULLIF(LEFT(EXCLUDED.annotation_json->>'analysis_error',1000),'')
                ELSE NULL
            END,
            analysis_updated_at=NOW(),
            updated_at=NOW()
        WHERE visual_assets.source_type=EXCLUDED.source_type
          AND ((EXCLUDED.source_type='reference' AND visual_assets.reference_key=EXCLUDED.reference_key)
            OR (EXCLUDED.source_type='telegram_message' AND visual_assets.chat_id=EXCLUDED.chat_id
                AND visual_assets.message_id=EXCLUDED.message_id))
        RETURNING id""",
        asset_key, payload["source_type"], payload.get("reference_key"), payload.get("chat_id"),
        payload.get("message_id"), payload.get("chat_title"), payload.get("message_date"),
        payload.get("message_url"), payload.get("message_caption", ""), payload.get("mime_type"),
        payload.get("width"), payload.get("height"), payload.get("byte_size"),
        payload.get("sha256"), payload.get("perceptual_hash"),
        json.dumps(payload.get("annotation", {}), ensure_ascii=False),
        json.dumps(payload.get("attributes", {}), ensure_ascii=False),
        preserve_existing_enrichment,
    )
    if row is None:
        raise ValueError("asset_key already belongs to a different source identity")
    asset_id = int(row["id"])
    model_identities = {
        (item["model_key"], item["model_revision"], item["preprocessing_key"])
        for item in payload["embeddings"]
    }
    # A complete Deep analysis replaces the whole vector set to remove stale crops.
    # A Fast/partial analysis only upserts its supplied global vectors and must retain prior crops.
    if not preserve_existing_enrichment:
        for model_key, model_revision, preprocessing_key in model_identities:
            await connection.execute(
                """DELETE FROM visual_asset_embeddings
                   WHERE asset_id=$1 AND model_key=$2 AND model_revision=$3 AND preprocessing_key=$4""",
                asset_id, model_key, model_revision, preprocessing_key,
            )
    for item in payload["embeddings"]:
        await connection.execute(
            """INSERT INTO visual_asset_embeddings (
                asset_id, model_key, model_revision, preprocessing_key,
                embedding_kind, crop_index, crop_label, embedding, is_l2_normalized
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8::vector,$9)
            ON CONFLICT (asset_id,model_key,model_revision,preprocessing_key,embedding_kind,crop_index)
            DO UPDATE SET crop_label=EXCLUDED.crop_label,
                          embedding=EXCLUDED.embedding,
                          is_l2_normalized=EXCLUDED.is_l2_normalized,
                          created_at=NOW()""",
            asset_id, item["model_key"], item["model_revision"], item["preprocessing_key"],
            item["embedding_kind"], item["crop_index"], item.get("crop_label"),
            vector_literal(item["vector"]), item.get("is_l2_normalized", True),
        )
    return asset_id


async def upsert_asset_and_embeddings(pool: asyncpg.Pool, payload: dict[str, Any]) -> int:
    async with pool.acquire() as connection:
        async with connection.transaction():
            if payload["source_type"] == "reference":
                storage_key = await connection.fetchval(
                    """SELECT storage_key FROM visual_assets
                       WHERE source_type='reference' AND reference_key=$1
                       FOR UPDATE""",
                    payload["reference_key"],
                )
                if not storage_key:
                    raise ValueError("Reference image must be uploaded to shared storage before indexing")
            return await _upsert_asset_on_connection(connection, payload)


async def upsert_assets_batch(
    pool: asyncpg.Pool,
    payloads: list[dict[str, Any]],
    *,
    upsert_fn=None,
) -> list[int]:
    """Atomically upsert one Telegram message page (maximum enforced by API schema)."""
    if not payloads:
        return []
    async with pool.acquire() as connection:
        async with connection.transaction():
            asset_ids = []
            upsert = upsert_fn or _upsert_asset_on_connection
            for payload in payloads:
                asset_ids.append(await upsert(connection, payload))
            return asset_ids


async def search_assets(
    pool: asyncpg.Pool,
    query_vector: list[float],
    crop_vectors: list[list[float]],
    chat_ids: list[int],
    model_key: str,
    model_revision: str,
    preprocessing_key: str,
    candidate_limit: int,
) -> list[dict[str, Any]]:
    # An empty scope means all indexed Telegram conversations. This supports
    # mobile search without requiring a local Telegram session/dialog list.
    # Over-fetch before exact-SHA grouping so repeated reposts do not consume the entire candidate pool.
    raw_candidate_limit = min(4_000, max(candidate_limit, candidate_limit * 2))
    by_asset: dict[int, dict[str, Any]] = {}
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.execute("SET LOCAL hnsw.ef_search = 200")
            await connection.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            rows = await connection.fetch(
                """SELECT a.id AS asset_id, a.asset_key, a.chat_id, a.message_id,
                          a.chat_title, a.message_date, a.message_url, a.message_caption,
                          a.mime_type, a.sha256, a.width, a.height, a.byte_size,
                          a.annotation_json, a.attributes_json,
                          1 - (e.embedding <=> $1::vector) AS cosine_similarity
                   FROM visual_asset_embeddings e
                   JOIN visual_assets a ON a.id=e.asset_id
                   WHERE e.model_key=$2 AND e.model_revision=$3
                     AND e.preprocessing_key=$4 AND e.embedding_kind='global'
                     AND a.source_type='telegram_message'
                     AND (cardinality($5::bigint[]) = 0 OR a.chat_id = ANY($5::bigint[]))
                   ORDER BY e.embedding <=> $1::vector
                   LIMIT $6""",
                vector_literal(query_vector), model_key, model_revision,
                preprocessing_key, chat_ids, raw_candidate_limit,
            )
            def add_row(row: asyncpg.Record) -> None:
                item = dict(row)
                asset_id = int(item["asset_id"])
                for key in ("annotation_json", "attributes_json"):
                    value = item.get(key)
                    if isinstance(value, str):
                        try:
                            item[key] = json.loads(value)
                        except json.JSONDecodeError:
                            item[key] = {}
                item["cosine_similarity"] = float(item["cosine_similarity"])
                item["chat_id"] = str(item["chat_id"])
                item["message_id"] = str(item["message_id"])
                item["asset_id"] = asset_id
                item["crop_similarity"] = None
                by_asset[asset_id] = item

            for row in rows:
                add_row(row)
            # Region queries are issued independently so pgvector's HNSW index can
            # retrieve nearest crop vectors before collapsing them by asset. The
            # vector window grows only when duplicate crops under-fill the unique
            # asset target; the hard ceiling prevents unbounded work per query crop.
            for crop_vector in crop_vectors[:6]:
                crop_fetch_limit = min(
                    MAX_CROP_VECTOR_FETCH, max(raw_candidate_limit * 2, 100)
                )
                while True:
                    crop_rows = await connection.fetch(
                        """WITH nearest AS MATERIALIZED (
                             SELECT e.asset_id, e.embedding <=> $1::vector AS distance
                             FROM visual_asset_embeddings e
                             JOIN visual_assets scope_asset ON scope_asset.id=e.asset_id
                             WHERE e.model_key=$2 AND e.model_revision=$3
                               AND e.preprocessing_key=$4
                               AND e.embedding_kind IN ('garment_crop','region_crop')
                               AND scope_asset.source_type='telegram_message'
                               AND (cardinality($6::bigint[]) = 0 OR scope_asset.chat_id=ANY($6::bigint[]))
                             ORDER BY e.embedding <=> $1::vector
                             LIMIT $5
                           ), best AS (
                             SELECT asset_id, MIN(distance) AS distance
                             FROM nearest GROUP BY asset_id
                           ), nearest_stats AS (
                             SELECT COUNT(*)::int AS fetched_vector_count FROM nearest
                           )
                           SELECT a.id AS asset_id, a.asset_key, a.chat_id, a.message_id,
                                  a.chat_title, a.message_date, a.message_url, a.message_caption,
                                  a.mime_type, a.sha256, a.width, a.height, a.byte_size,
                                  a.annotation_json, a.attributes_json, 1-best.distance AS crop_similarity,
                                  CASE WHEN ge.embedding IS NULL THEN 0.0
                                       ELSE 1 - (ge.embedding <=> $8::vector) END AS cosine_similarity,
                                  nearest_stats.fetched_vector_count
                           FROM best CROSS JOIN nearest_stats
                           JOIN visual_assets a ON a.id=best.asset_id
                           LEFT JOIN visual_asset_embeddings ge ON ge.asset_id=a.id
                             AND ge.model_key=$2 AND ge.model_revision=$3
                             AND ge.preprocessing_key=$4 AND ge.embedding_kind='global'
                           WHERE a.source_type='telegram_message'
                             AND (cardinality($6::bigint[]) = 0 OR a.chat_id=ANY($6::bigint[]))
                           ORDER BY best.distance LIMIT $7""",
                        vector_literal(crop_vector), model_key, model_revision,
                        preprocessing_key, crop_fetch_limit, chat_ids,
                        raw_candidate_limit, vector_literal(query_vector),
                    )
                    if not crop_rows:
                        break

                    fetched_vector_count = int(crop_rows[0]["fetched_vector_count"])
                    unique_asset_count = len(crop_rows)
                    for row in crop_rows:
                        item = dict(row)
                        item.pop("fetched_vector_count", None)
                        asset_id = int(item["asset_id"])
                        existing = by_asset.get(asset_id)
                        similarity = float(item["crop_similarity"])
                        if existing is None:
                            for key in ("annotation_json", "attributes_json"):
                                value = item.get(key)
                                if isinstance(value, str):
                                    try:
                                        item[key] = json.loads(value)
                                    except json.JSONDecodeError:
                                        item[key] = {}
                            item["cosine_similarity"] = float(item["cosine_similarity"] or 0.0)
                            item["chat_id"] = str(item["chat_id"])
                            item["message_id"] = str(item["message_id"])
                            item["asset_id"] = asset_id
                            item["crop_similarity"] = similarity
                            by_asset[asset_id] = item
                        elif existing.get("crop_similarity") is None or similarity > existing["crop_similarity"]:
                            existing["crop_similarity"] = similarity

                    next_limit = _next_crop_vector_fetch_limit(
                        crop_fetch_limit,
                        fetched_vector_count=fetched_vector_count,
                        unique_asset_count=unique_asset_count,
                        target_asset_count=raw_candidate_limit,
                    )
                    if next_limit is None:
                        break
                    crop_fetch_limit = next_limit
    return list(by_asset.values())


async def get_search_index_coverage(
    pool: asyncpg.Pool,
    *,
    model_key: str,
    model_revision: str,
    preprocessing_key: str,
    chat_ids: list[int],
) -> dict[str, Any]:
    """Report exact-model coverage for Telegram assets without reading image bytes."""
    async with pool.acquire() as connection:
        row = await connection.fetchrow(
            """SELECT
                 COUNT(*)::int AS candidate_asset_count,
                 COUNT(*) FILTER (WHERE EXISTS (
                     SELECT 1 FROM visual_asset_embeddings e
                     WHERE e.asset_id=a.id AND e.model_key=$1 AND e.model_revision=$2
                       AND e.preprocessing_key=$3 AND e.embedding_kind='global'
                 ))::int AS global_indexed_assets,
                 COUNT(*) FILTER (WHERE EXISTS (
                     SELECT 1 FROM visual_asset_embeddings e
                     WHERE e.asset_id=a.id AND e.model_key=$1 AND e.model_revision=$2
                       AND e.preprocessing_key=$3
                       AND e.embedding_kind IN ('garment_crop','region_crop')
                 ))::int AS crop_indexed_assets,
                 COUNT(*) FILTER (WHERE (
                     (CASE WHEN jsonb_typeof(a.attributes_json->'garment_categories')='array'
                           THEN jsonb_array_length(a.attributes_json->'garment_categories') ELSE 0 END) > 0
                     OR (CASE WHEN jsonb_typeof(a.attributes_json->'colors')='array'
                              THEN jsonb_array_length(a.attributes_json->'colors') ELSE 0 END) > 0
                     OR (CASE WHEN jsonb_typeof(a.attributes_json->'cuts')='array'
                              THEN jsonb_array_length(a.attributes_json->'cuts') ELSE 0 END) > 0
                     OR a.attributes_json ? 'attribute_scores'
                 ))::int AS deep_attribute_assets,
                 MIN(a.message_date) AS oldest_message_date,
                 MAX(a.message_date) AS newest_message_date
               FROM visual_assets a
               WHERE a.source_type='telegram_message'
                 AND (cardinality($4::bigint[])=0 OR a.chat_id=ANY($4::bigint[]))""",
            model_key, model_revision, preprocessing_key, chat_ids,
        )
    data = dict(row) if row else {}
    total = int(data.get("candidate_asset_count") or 0)
    global_count = int(data.get("global_indexed_assets") or 0)
    crop_count = int(data.get("crop_indexed_assets") or 0)
    attribute_count = int(data.get("deep_attribute_assets") or 0)
    data.update({
        "candidate_asset_count": total,
        "global_indexed_assets": global_count,
        "crop_indexed_assets": crop_count,
        "deep_attribute_assets": attribute_count,
        "missing_global_assets": max(0, total - global_count),
        "global_coverage_percent": round(100 * global_count / total, 2) if total else 0.0,
        "crop_coverage_percent": round(100 * crop_count / total, 2) if total else 0.0,
        "deep_attribute_coverage_percent": round(100 * attribute_count / total, 2) if total else 0.0,
        "model_key": model_key,
        "model_revision": model_revision,
        "preprocessing_key": preprocessing_key,
    })
    return data

async def delete_reference_asset(pool: asyncpg.Pool, reference_key: str) -> bool:
    """Delete reference metadata and enqueue its object in the same transaction."""
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.fetchval(
                "SELECT pg_advisory_xact_lock(hashtextextended('visual-search-object-storage-lifecycle', 0))"
            )
            row = await connection.fetchrow(
                """SELECT storage_key FROM visual_assets
                   WHERE source_type='reference' AND reference_key=$1
                   FOR UPDATE""",
                reference_key,
            )
            if row is None:
                return False
            storage_key = row["storage_key"]
            if storage_key:
                await enqueue_storage_cleanup(connection, "reference", str(storage_key))
            await connection.execute(
                "DELETE FROM relevance_feedback WHERE reference_key=$1", reference_key
            )
            await connection.execute(
                "DELETE FROM visual_assets WHERE source_type='reference' AND reference_key=$1",
                reference_key,
            )
    return True


async def delete_all_reference_assets(pool: asyncpg.Pool) -> int:
    """Delete references and enqueue every stored object atomically."""
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.fetchval(
                "SELECT pg_advisory_xact_lock(hashtextextended('visual-search-object-storage-lifecycle', 0))"
            )
            rows = await connection.fetch(
                """SELECT storage_key FROM visual_assets
                   WHERE source_type='reference' AND storage_key IS NOT NULL
                   ORDER BY id FOR UPDATE"""
            )
            for row in rows:
                await enqueue_storage_cleanup(connection, "reference", str(row["storage_key"]))
            await connection.execute(
                "DELETE FROM relevance_feedback WHERE reference_key IN "
                "(SELECT reference_key FROM visual_assets WHERE source_type='reference')"
            )
            result = await connection.execute(
                "DELETE FROM visual_assets WHERE source_type='reference'"
            )
    try:
        return int(result.split()[-1])
    except (ValueError, IndexError):
        return 0


async def update_asset_annotation(pool: asyncpg.Pool, asset_id: int, annotation: dict[str, Any],
                                  attributes: dict[str, Any]) -> bool:
    async with pool.acquire() as connection:
        result = await connection.execute(
            "UPDATE visual_assets SET annotation_json=$2::jsonb,attributes_json=$3::jsonb,updated_at=NOW() WHERE id=$1",
            asset_id, json.dumps(annotation, ensure_ascii=False), json.dumps(attributes, ensure_ascii=False),
        )
    return result.endswith("1")



async def create_reference_asset(
    pool: asyncpg.Pool,
    *,
    reference_key: str,
    original_filename: str,
    mime_type: str,
    width: int,
    height: int,
    byte_size: int,
    sha256: str,
    storage_key: str,
    *,
    require_staged: bool = False,
) -> int:
    asset_key = f"ref:{reference_key}"
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.fetchval(
                "SELECT pg_advisory_xact_lock(hashtextextended('visual-search-object-storage-lifecycle', 0))"
            )
            existing = await connection.fetchrow(
                """SELECT storage_key FROM visual_assets
                   WHERE source_type='reference' AND reference_key=$1
                   FOR UPDATE""",
                reference_key,
            )
            previous_storage_key = str(existing["storage_key"]) if existing and existing["storage_key"] else None
            row = await connection.fetchrow(
                """INSERT INTO visual_assets (
                       asset_key, source_type, reference_key, mime_type, width, height,
                       byte_size, sha256, storage_key, original_filename,
                       analysis_status, annotation_json, attributes_json
                   ) VALUES ($1,'reference',$2,$3,$4,$5,$6,$7,$8,$9,'pending','{}'::jsonb,'{}'::jsonb)
                   ON CONFLICT (asset_key) DO UPDATE SET
                       mime_type=EXCLUDED.mime_type,
                       width=EXCLUDED.width,
                       height=EXCLUDED.height,
                       byte_size=EXCLUDED.byte_size,
                       sha256=EXCLUDED.sha256,
                       storage_key=EXCLUDED.storage_key,
                       original_filename=EXCLUDED.original_filename,
                       analysis_status='pending',
                       analysis_error=NULL,
                       analysis_updated_at=NOW(),
                       updated_at=NOW()
                   WHERE visual_assets.source_type='reference'
                     AND visual_assets.reference_key=EXCLUDED.reference_key
                   RETURNING id""",
                asset_key, reference_key, mime_type, width, height, byte_size,
                sha256, storage_key, original_filename,
            )
            if row is not None:
                reservation_cancelled = await cancel_staged_storage_cleanup(
                    connection, "reference", storage_key
                )
                if require_staged and not reservation_cancelled:
                    raise ValueError("Reference upload reservation expired; retry the upload")
                if previous_storage_key and previous_storage_key != storage_key:
                    await enqueue_storage_cleanup(connection, "reference", previous_storage_key)
    if row is None:
        raise ValueError("Reference key belongs to a different asset identity")
    return int(row["id"])


async def list_reference_assets(pool: asyncpg.Pool) -> list[dict[str, Any]]:
    async with pool.acquire() as connection:
        rows = await connection.fetch(
            """SELECT a.reference_key AS id, a.id AS asset_id,
                      COALESCE(a.original_filename, a.asset_key) AS name,
                      a.mime_type, a.width, a.height, a.byte_size, a.sha256,
                      a.annotation_json, a.attributes_json,
                      a.analysis_status, a.analysis_error, a.analysis_updated_at,
                      a.created_at AS added_at,
                      a.attributes_json->'safety_analysis' AS safety_analysis,
                      a.attributes_json->'target_audience_analysis' AS target_audience_analysis,
                      EXISTS (
                          SELECT 1 FROM visual_asset_embeddings e
                          WHERE e.asset_id=a.id AND e.embedding_kind='global'
                      ) AS embedding_ready,
                      ARRAY(
                          SELECT DISTINCT e.model_key
                          FROM visual_asset_embeddings e
                          WHERE e.asset_id=a.id AND e.embedding_kind='global'
                          ORDER BY e.model_key
                      ) AS embedding_models
               FROM visual_assets a
               WHERE a.source_type='reference'
               ORDER BY a.created_at, a.id"""
        )
    result = []
    for row in rows:
        item = dict(row)
        for key in ("annotation_json", "attributes_json", "safety_analysis", "target_audience_analysis"):
            value = item.get(key)
            if isinstance(value, str):
                try:
                    item[key] = json.loads(value)
                except json.JSONDecodeError:
                    item[key] = {} if key.endswith("_json") else None
        result.append(item)
    return result


async def get_reference_storage_key(pool: asyncpg.Pool, reference_key: str) -> str | None:
    async with pool.acquire() as connection:
        return await connection.fetchval(
            """SELECT storage_key FROM visual_assets
               WHERE source_type='reference' AND reference_key=$1""",
            reference_key,
        )


async def list_reference_storage_keys(pool: asyncpg.Pool) -> list[str]:
    async with pool.acquire() as connection:
        rows = await connection.fetch(
            """SELECT storage_key FROM visual_assets
               WHERE source_type='reference' AND storage_key IS NOT NULL"""
        )
    return [str(row["storage_key"]) for row in rows]


async def update_reference_analysis_status(
    pool: asyncpg.Pool,
    reference_key: str,
    status: str,
    error: str | None = None,
) -> bool:
    if status not in {"pending", "processing", "failed"}:
        raise ValueError("Unsupported reference analysis status")
    async with pool.acquire() as connection:
        result = await connection.execute(
            """UPDATE visual_assets
               SET analysis_status=$2, analysis_error=$3,
                   analysis_updated_at=NOW(), updated_at=NOW()
               WHERE source_type='reference' AND reference_key=$1""",
            reference_key, status, error[:1000] if error else None,
        )
    return result.endswith("1")



async def replace_telegram_asset_preview_key(
    pool: asyncpg.Pool, asset_id: int, storage_key: str, *, require_staged: bool = False
) -> tuple[bool, str | None]:
    """Atomically replace a Telegram asset preview key and return its previous key."""
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.fetchval(
                "SELECT pg_advisory_xact_lock(hashtextextended('visual-search-object-storage-lifecycle', 0))"
            )
            row = await connection.fetchrow(
                """SELECT preview_storage_key FROM visual_assets
                   WHERE id=$1 AND source_type='telegram_message'
                   FOR UPDATE""",
                asset_id,
            )
            if row is None:
                return False, None
            previous_key = row["preview_storage_key"]
            await connection.execute(
                """UPDATE visual_assets
                   SET preview_storage_key=$2, updated_at=NOW()
                   WHERE id=$1 AND source_type='telegram_message'""",
                asset_id, storage_key,
            )
            reservation_cancelled = await cancel_staged_storage_cleanup(
                connection, "telegram_preview", storage_key
            )
            if require_staged and not reservation_cancelled:
                raise ValueError("Preview upload reservation expired; retry the upload")
            if previous_key and str(previous_key) != storage_key:
                await enqueue_storage_cleanup(connection, "telegram_preview", str(previous_key))
    return True, previous_key


async def get_telegram_asset_preview_key(pool: asyncpg.Pool, asset_id: int) -> str | None:
    async with pool.acquire() as connection:
        return await connection.fetchval(
            """SELECT preview_storage_key FROM visual_assets
               WHERE id=$1 AND source_type='telegram_message'""",
            asset_id,
        )
