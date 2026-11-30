from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any
from uuid import UUID

from .core.ranking import merge_attribute_payloads

try:
    import asyncpg
except ImportError:  # Allows schema/unit tests without the deployment database driver.
    asyncpg = None  # type: ignore[assignment]

BASE_DIR = Path(__file__).resolve().parent.parent
SCHEMA_FILE = BASE_DIR / "sql" / "001_initial.sql"
FEEDBACK_MODE_MIGRATION_FILE = BASE_DIR / "sql" / "002_feedback_per_mode.sql"
BLIND_REVIEW_MIGRATION_FILE = BASE_DIR / "sql" / "003_blind_review_sessions.sql"


async def open_pool(database_url: str) -> asyncpg.Pool:
    if asyncpg is None:
        raise RuntimeError("asyncpg is required when DATABASE_URL is configured")
    normalized = database_url.replace("postgres://", "postgresql://", 1)
    return await asyncpg.create_pool(
        dsn=normalized,
        min_size=1,
        max_size=8,
        command_timeout=30,
        server_settings={"application_name": "telegram-visual-search-v2"},
    )


async def initialize(pool: asyncpg.Pool) -> None:
    migrations = (
        (1, SCHEMA_FILE),
        (2, FEEDBACK_MODE_MIGRATION_FILE),
        (3, BLIND_REVIEW_MIGRATION_FILE),
    )
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.execute(
                """CREATE TABLE IF NOT EXISTS schema_migrations (
                     version INTEGER PRIMARY KEY,
                     schema_sha256 CHAR(64) NOT NULL,
                     applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                   )"""
            )
            for version, migration_path in migrations:
                source = migration_path.read_text(encoding="utf-8")
                digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
                applied_digest = await connection.fetchval(
                    "SELECT schema_sha256 FROM schema_migrations WHERE version=$1",
                    version,
                )
                if applied_digest is not None:
                    if str(applied_digest).strip() != digest:
                        raise RuntimeError(
                            f"Schema migration {version} changed after it was applied. "
                            "Create a new numbered migration instead of editing history."
                        )
                    continue
                await connection.execute(source)
                await connection.execute(
                    """INSERT INTO schema_migrations(version,schema_sha256)
                       VALUES($1,$2)""",
                    version, digest,
                )


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(format(float(value), ".8g") for value in values) + "]"



def _parse_vector(value: Any) -> list[float]:
    if isinstance(value, (list, tuple)):
        result = [float(item) for item in value]
    else:
        text = str(value).strip()
        if not (text.startswith("[") and text.endswith("]")):
            raise ValueError("Stored vector has an invalid format")
        result = [float(item) for item in text[1:-1].split(",") if item.strip()]
    if len(result) != 512 or any(not math.isfinite(item) for item in result):
        raise ValueError("Stored reference vector is invalid")
    norm = math.sqrt(sum(item * item for item in result))
    if not 0.98 <= norm <= 1.02:
        raise ValueError("Stored reference vector is not L2-normalized")
    return result


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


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
            """SELECT a.id AS asset_id, a.storage_key, a.analysis_status,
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


async def upsert_assets_batch(pool: asyncpg.Pool, payloads: list[dict[str, Any]]) -> list[int]:
    """Atomically upsert one Telegram message page (maximum enforced by API schema)."""
    if not payloads:
        return []
    async with pool.acquire() as connection:
        async with connection.transaction():
            asset_ids = []
            for payload in payloads:
                asset_ids.append(await _upsert_asset_on_connection(connection, payload))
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
            # retrieve nearest crop vectors before collapsing them by asset.
            for crop_vector in crop_vectors[:6]:
                crop_rows = await connection.fetch(
                    """WITH nearest AS (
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
                       )
                       SELECT a.id AS asset_id, a.asset_key, a.chat_id, a.message_id,
                              a.chat_title, a.message_date, a.message_url, a.message_caption,
                              a.mime_type, a.sha256, a.width, a.height, a.byte_size,
                              a.annotation_json, a.attributes_json, 1-best.distance AS crop_similarity,
                              CASE WHEN ge.embedding IS NULL THEN 0.0
                                   ELSE 1 - (ge.embedding <=> $8::vector) END AS cosine_similarity
                       FROM best JOIN visual_assets a ON a.id=best.asset_id
                       LEFT JOIN visual_asset_embeddings ge ON ge.asset_id=a.id
                         AND ge.model_key=$2 AND ge.model_revision=$3
                         AND ge.preprocessing_key=$4 AND ge.embedding_kind='global'
                       WHERE a.source_type='telegram_message'
                         AND (cardinality($6::bigint[]) = 0 OR a.chat_id=ANY($6::bigint[]))
                       ORDER BY best.distance LIMIT $7""",
                    vector_literal(crop_vector), model_key, model_revision,
                    preprocessing_key, max(raw_candidate_limit * 2, 100), chat_ids, raw_candidate_limit, vector_literal(query_vector),
                )
                for row in crop_rows:
                    item = dict(row)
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


async def create_job(pool: asyncpg.Pool, *, job_id: UUID, title: str, search_mode: str,
                     selected_chat_ids: list[int], requested_since: Any, top_k: int,
                     max_messages: int = 2000, analysis_depth: str = "deep") -> None:
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.execute(
                """INSERT INTO search_jobs(
                       id,title,search_mode,selected_chat_ids,status,requested_since,top_k,max_messages,analysis_depth
                   ) VALUES($1,$2,$3,$4,'queued',$5,$6,$7,$8)""",
                job_id, title, search_mode, selected_chat_ids, requested_since, top_k,
                max_messages, analysis_depth,
            )
            await connection.executemany(
                """INSERT INTO job_chat_checkpoints(job_id,chat_id,status)
                   VALUES($1,$2,'pending') ON CONFLICT DO NOTHING""",
                [(job_id, chat_id) for chat_id in selected_chat_ids],
            )


async def get_job(pool: asyncpg.Pool, job_id: UUID) -> dict[str, Any] | None:
    async with pool.acquire() as connection:
        job = await connection.fetchrow("SELECT * FROM search_jobs WHERE id=$1", job_id)
        if not job:
            return None
        checkpoints = await connection.fetch(
            "SELECT * FROM job_chat_checkpoints WHERE job_id=$1 ORDER BY chat_id", job_id
        )
    result = dict(job)
    result["id"] = str(result["id"])
    result["selected_chat_ids"] = [str(item) for item in result["selected_chat_ids"]]
    progress = result.get("progress_json")
    if isinstance(progress, str):
        result["progress_json"] = json.loads(progress)
    result["chats"] = []
    for cp in checkpoints:
        item = dict(cp)
        item["job_id"] = str(item["job_id"])
        item["chat_id"] = str(item["chat_id"])
        result["chats"].append(item)
    return result


async def checkpoint_chat(pool: asyncpg.Pool, job_id: UUID, data: dict[str, Any]) -> None:
    async with pool.acquire() as connection:
        async with connection.transaction():
            exists = await connection.fetchval(
                "SELECT 1 FROM search_jobs WHERE id=$1 AND $2=ANY(selected_chat_ids)",
                job_id, int(data["chat_id"]),
            )
            if not exists:
                raise LookupError("Chat is not part of this search job")
            await connection.execute(
                """INSERT INTO job_chat_checkpoints(
                     job_id,chat_id,chat_title,last_message_id,last_message_date,
                     scanned_count,image_count,indexed_count,skipped_count,status,updated_at
                   ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,NOW())
                   ON CONFLICT(job_id,chat_id) DO UPDATE SET
                     chat_title=EXCLUDED.chat_title,
                     last_message_id=CASE WHEN job_chat_checkpoints.last_message_id IS NULL THEN EXCLUDED.last_message_id
                                          WHEN EXCLUDED.last_message_id IS NULL THEN job_chat_checkpoints.last_message_id
                                          ELSE LEAST(EXCLUDED.last_message_id,job_chat_checkpoints.last_message_id) END,
                     last_message_date=COALESCE(EXCLUDED.last_message_date,job_chat_checkpoints.last_message_date),
                     scanned_count=GREATEST(EXCLUDED.scanned_count,job_chat_checkpoints.scanned_count),
                     image_count=GREATEST(EXCLUDED.image_count,job_chat_checkpoints.image_count),
                     indexed_count=GREATEST(EXCLUDED.indexed_count,job_chat_checkpoints.indexed_count),
                     skipped_count=GREATEST(EXCLUDED.skipped_count,job_chat_checkpoints.skipped_count),
                     status=EXCLUDED.status,updated_at=NOW()""",
                job_id, int(data["chat_id"]), data.get("chat_title", ""),
                data.get("last_message_id"), data.get("last_message_date"),
                data.get("scanned_count", 0), data.get("image_count", 0),
                data.get("indexed_count", 0), data.get("skipped_count", 0),
                data.get("status", "running"),
            )
            await connection.execute(
                """UPDATE search_jobs SET status='running',updated_at=NOW()
                   WHERE id=$1 AND status IN ('queued','running') AND pause_requested=FALSE""",
                job_id,
            )


async def request_job_pause(pool: asyncpg.Pool, job_id: UUID) -> dict[str, Any] | None:
    async with pool.acquire() as connection:
        row = await connection.fetchrow(
            """UPDATE search_jobs
               SET status=CASE WHEN status='queued' THEN 'paused' ELSE status END,
                   pause_requested=(status='running'),
                   worker_lease_until=CASE WHEN status='queued' THEN NULL ELSE worker_lease_until END,
                   updated_at=NOW()
               WHERE id=$1 AND status IN ('queued','running','paused')
               RETURNING status,pause_requested""",
            job_id,
        )
    return dict(row) if row else None


async def requeue_job(pool: asyncpg.Pool, job_id: UUID) -> bool:
    async with pool.acquire() as connection:
        result = await connection.execute(
            """UPDATE search_jobs
               SET status='queued',pause_requested=FALSE,worker_lease_until=NULL,updated_at=NOW()
               WHERE id=$1 AND status='paused'""",
            job_id,
        )
    return result.endswith("1")


async def set_job_status(pool: asyncpg.Pool, job_id: UUID, status: str) -> bool:
    async with pool.acquire() as connection:
        result = await connection.execute(
            """UPDATE search_jobs SET status=$2,updated_at=NOW(),
                      pause_requested=FALSE,
                      worker_lease_until=CASE WHEN $2 IN ('paused','queued','completed','failed','cancelled')
                                               THEN NULL ELSE worker_lease_until END
               WHERE id=$1""",
            job_id, status,
        )
    return result.endswith("1")


async def create_evaluation_session(
    pool: asyncpg.Pool,
    *,
    session_id: UUID,
    reference_key: str,
    query_family_id: str,
    search_mode: str,
    split: str,
    judgment_guideline_version: str,
    candidate_pool_candidate_ids: list[int],
    review_candidate_order_ids: list[int],
    candidate_pool_sha256: str,
    fashionclip_retrieved_candidate_ids: list[int],
    moda_retrieved_candidate_ids: list[int],
    fashionclip_ranked_candidate_ids: list[int],
    moda_ranked_candidate_ids: list[int],
    fashionclip_model_revision: str,
    fashionclip_preprocessing_key: str,
    moda_model_revision: str,
    moda_preprocessing_key: str,
    min_score_threshold: float = 0.0,
) -> None:
    if not isinstance(min_score_threshold, (int, float)) or not 0.0 <= float(min_score_threshold) <= 1.0:
        raise ValueError("Evaluation min_score_threshold must be between 0 and 1.")
    pool_ids = [int(value) for value in candidate_pool_candidate_ids]
    if not pool_ids or len(pool_ids) != len(set(pool_ids)):
        raise ValueError("Evaluation candidate pool must contain unique asset IDs.")
    expected_digest = hashlib.sha256(
        "\n".join(sorted(str(value) for value in pool_ids)).encode("utf-8")
    ).hexdigest()
    if expected_digest != str(candidate_pool_sha256).lower():
        raise ValueError("Evaluation candidate pool SHA-256 does not match its IDs.")
    pool_set = set(pool_ids)
    review_order = [int(value) for value in review_candidate_order_ids]
    if len(review_order) != len(pool_ids) or set(review_order) != pool_set:
        raise ValueError("Review candidate order must be an exact permutation of the candidate pool.")
    for label, values in (
        ("FashionCLIP retrieved", fashionclip_retrieved_candidate_ids),
        ("MODA retrieved", moda_retrieved_candidate_ids),
        ("FashionCLIP ranked", fashionclip_ranked_candidate_ids),
        ("MODA ranked", moda_ranked_candidate_ids),
    ):
        normalized = [int(value) for value in values]
        if len(normalized) != len(set(normalized)) or not set(normalized).issubset(pool_set):
            raise ValueError(f"{label} asset IDs must be unique members of the common candidate pool.")
    async with pool.acquire() as connection:
        existing_family = await connection.fetchval(
            """SELECT 1 FROM search_evaluation_sessions
               WHERE query_family_id=$1 AND search_mode=$2 AND split=$3""",
            query_family_id, search_mode, split,
        )
        if existing_family:
            raise ValueError("This independent query family has already been reviewed in this search mode and split.")
        await connection.execute(
            """INSERT INTO search_evaluation_sessions(
                 id,reference_key,query_family_id,search_mode,split,
                 judgment_guideline_version,candidate_pool_candidate_ids,candidate_pool_sha256,
                 review_candidate_order_ids,fashionclip_retrieved_candidate_ids,moda_retrieved_candidate_ids,
                 fashionclip_ranked_candidate_ids,moda_ranked_candidate_ids,
                 fashionclip_model_revision,fashionclip_preprocessing_key,
                 moda_model_revision,moda_preprocessing_key,min_score_threshold)
               VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)""",
            session_id, reference_key, query_family_id, search_mode, split,
            judgment_guideline_version, pool_ids, expected_digest,
            review_order, fashionclip_retrieved_candidate_ids, moda_retrieved_candidate_ids,
            fashionclip_ranked_candidate_ids, moda_ranked_candidate_ids,
            fashionclip_model_revision, fashionclip_preprocessing_key,
            moda_model_revision, moda_preprocessing_key, float(min_score_threshold),
        )


async def get_evaluation_session(
    pool: asyncpg.Pool, session_id: UUID, *, reviewer_id: str = "owner"
) -> dict[str, Any] | None:
    async with pool.acquire() as connection:
        record = await connection.fetchrow(
            """SELECT * FROM search_evaluation_sessions WHERE id=$1""",
            session_id,
        )
        if not record:
            return None
        rows = await connection.fetch(
            """SELECT a.id AS asset_id,a.asset_key,a.sha256,a.chat_id,a.message_id,
                      a.chat_title,a.message_date,a.message_url,a.message_caption,
                      a.mime_type,a.width,a.height,a.byte_size,a.annotation_json,
                      a.attributes_json
               FROM visual_assets a
               WHERE a.id=ANY($1::bigint[])""",
            record["candidate_pool_candidate_ids"],
        )
        feedback = await connection.fetch(
            """SELECT candidate_asset_id
               FROM relevance_feedback
               WHERE review_session_id=$1 AND reviewer_id=$2""",
            session_id, reviewer_id,
        )
    by_id = {int(row["asset_id"]): dict(row) for row in rows}
    ordered_ids = [int(value) for value in record["review_candidate_order_ids"]]
    candidates = [by_id[value] for value in ordered_ids if value in by_id]
    for item in candidates:
        for key in ("annotation_json", "attributes_json"):
            if isinstance(item.get(key), str):
                try:
                    item[key] = json.loads(item[key])
                except json.JSONDecodeError:
                    item[key] = {}
        if item.get("chat_id") is not None:
            item["chat_id"] = str(item["chat_id"])
        if item.get("message_id") is not None:
            item["message_id"] = str(item["message_id"])
    return {
        "session_id": str(record["id"]),
        "reference_key": str(record["reference_key"]),
        "query_family_id": str(record["query_family_id"]),
        "search_mode": str(record["search_mode"]),
        "min_score_threshold": float(record["min_score_threshold"]),
        "candidate_pool_sha256": str(record["candidate_pool_sha256"]).strip(),
        "candidate_pool_candidate_ids": [int(value) for value in record["candidate_pool_candidate_ids"]],
        "review_candidate_order_ids": ordered_ids,
        "review_candidate_items": candidates,
        "reviewed_candidate_asset_ids": [int(row["candidate_asset_id"]) for row in feedback],
        "candidate_count": len(ordered_ids),
    }


async def save_feedback(
    pool: asyncpg.Pool,
    *,
    reference_key: str,
    candidate_asset_id: int,
    rating: str,
    reason: str | None,
    search_mode: str,
    reviewer_id: str = "owner",
    review_session_id: UUID | None = None,
    reviewed_candidate_order: int | None = None,
    candidate_pool_sha256: str | None = None,
) -> None:
    async with pool.acquire() as connection:
        if review_session_id is not None:
            session = await connection.fetchrow(
                """SELECT reference_key,search_mode,candidate_pool_candidate_ids,candidate_pool_sha256,
                      review_candidate_order_ids
                   FROM search_evaluation_sessions WHERE id=$1""",
                review_session_id,
            )
            if not session:
                raise ValueError("Blind review session does not exist.")
            if str(session["reference_key"]) != reference_key or session["search_mode"] != search_mode:
                raise ValueError("Feedback reference or search mode does not match the review session.")
            if candidate_asset_id not in set(session["candidate_pool_candidate_ids"]):
                raise ValueError("Feedback candidate is outside the blind review candidate pool.")
            expected_order = list(session["review_candidate_order_ids"]).index(candidate_asset_id)
            if reviewed_candidate_order is None or reviewed_candidate_order != expected_order:
                raise ValueError("Feedback review order does not match the persisted blind-review order.")
            if candidate_pool_sha256 and str(session["candidate_pool_sha256"]).strip() != candidate_pool_sha256:
                raise ValueError("Feedback candidate pool digest does not match the review session.")
        await connection.execute(
            """INSERT INTO relevance_feedback(
                 reference_key,candidate_asset_id,rating,reason,search_mode,
                 reviewer_id,review_session_id,reviewed_candidate_order,candidate_pool_sha256,reviewed_at)
               VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,NOW())
               ON CONFLICT(reference_key,candidate_asset_id,search_mode,reviewer_id) DO UPDATE SET
                 rating=EXCLUDED.rating,reason=EXCLUDED.reason,
                 review_session_id=EXCLUDED.review_session_id,
                 reviewed_candidate_order=EXCLUDED.reviewed_candidate_order,
                 candidate_pool_sha256=EXCLUDED.candidate_pool_sha256,reviewed_at=NOW()""",
            reference_key, candidate_asset_id, rating, reason, search_mode,
            reviewer_id, review_session_id, reviewed_candidate_order, candidate_pool_sha256,
        )


async def export_evaluation_rows(pool: asyncpg.Pool) -> list[dict[str, Any]]:
    """Export complete blind-review sessions, preserving all independent reviewers."""
    async with pool.acquire() as connection:
        rows = await connection.fetch(
            """SELECT s.*,f.reviewer_id,f.candidate_asset_id,f.rating,f.reviewed_at
               FROM search_evaluation_sessions s
               JOIN relevance_feedback f ON f.review_session_id=s.id
               ORDER BY s.created_at,f.reviewer_id,f.candidate_asset_id"""
        )
    sessions: dict[str, dict[str, Any]] = {}
    for row in rows:
        session_id = str(row["id"])
        session = sessions.setdefault(session_id, {
            "record": row,
            "reviewers": {},
        })
        reviewer_id = str(row["reviewer_id"])
        reviewer = session["reviewers"].setdefault(reviewer_id, {
            "grades": {},
            "judged_at": row["reviewed_at"],
        })
        reviewer["grades"][str(int(row["candidate_asset_id"]))] = (
            2 if row["rating"] == "relevant" else
            1 if row["rating"] == "somewhat_relevant" else 0
        )
        if row["reviewed_at"] > reviewer["judged_at"]:
            reviewer["judged_at"] = row["reviewed_at"]

    output: list[dict[str, Any]] = []
    for session_id, session in sessions.items():
        record = session["record"]
        pool_ids = [str(int(value)) for value in record["candidate_pool_candidate_ids"]]
        pool_set = set(pool_ids)
        complete_reviewers = {
            reviewer_id: reviewer
            for reviewer_id, reviewer in session["reviewers"].items()
            if set(reviewer["grades"]) == pool_set
        }
        # Incomplete reviewers are omitted rather than treating missing judgments
        # as irrelevant. A single complete reviewer remains useful, but agreement
        # is reported as non-estimable by the evaluator.
        if not complete_reviewers:
            continue

        reviewer_ids = sorted(complete_reviewers)
        reviewer_judgments = [
            {
                "reviewer_id": reviewer_id,
                "relevance_grades": complete_reviewers[reviewer_id]["grades"],
            }
            for reviewer_id in reviewer_ids
        ]
        consensus_grades: dict[str, int] = {}
        for candidate_id in pool_ids:
            votes = [reviewer["grades"][candidate_id] for reviewer in complete_reviewers.values()]
            counts = {grade: votes.count(grade) for grade in (0, 1, 2)}
            highest = max(counts.values())
            # Conservative tie-break: lower relevance grade wins.
            consensus_grades[candidate_id] = min(
                grade for grade, count in counts.items() if count == highest
            )
        relevant = [candidate_id for candidate_id, grade in consensus_grades.items() if grade > 0]
        judged_at = max(reviewer["judged_at"] for reviewer in complete_reviewers.values())
        output.append({
            "query_id": session_id,
            "query_family_id": str(record["query_family_id"]),
            "search_mode": record["search_mode"],
            "min_score_threshold": float(record["min_score_threshold"]),
            "split": record["split"],
            "synthetic": False,
            "fully_judged_negative": not relevant,
            "judgment_source": "human",
            "reviewer_ids": reviewer_ids,
            "reviewer_judgments": reviewer_judgments,
            "judgment_guideline_version": record["judgment_guideline_version"],
            "judged_at": judged_at.isoformat(),
            "candidate_pool_candidate_ids": pool_ids,
            "candidate_pool_sha256": str(record["candidate_pool_sha256"]).strip(),
            "relevant_candidate_ids": relevant,
            "relevance_grades": consensus_grades,
            "fashionclip_retrieved_candidate_ids": [
                str(int(value)) for value in record["fashionclip_retrieved_candidate_ids"]
            ],
            "moda_retrieved_candidate_ids": [
                str(int(value)) for value in record["moda_retrieved_candidate_ids"]
            ],
            "fashionclip_ranked_candidate_ids": [
                str(int(value)) for value in record["fashionclip_ranked_candidate_ids"]
            ],
            "moda_ranked_candidate_ids": [
                str(int(value)) for value in record["moda_ranked_candidate_ids"]
            ],
            "fashionclip_model_revision": record["fashionclip_model_revision"],
            "fashionclip_preprocessing_key": record["fashionclip_preprocessing_key"],
            "moda_model_revision": record["moda_model_revision"],
            "moda_preprocessing_key": record["moda_preprocessing_key"],
        })
    return output


async def list_telegram_preview_keys_for_chat(pool: asyncpg.Pool, chat_id: int) -> list[str]:
    async with pool.acquire() as connection:
        rows = await connection.fetch(
            """SELECT preview_storage_key FROM visual_assets
               WHERE source_type='telegram_message' AND chat_id=$1
                 AND preview_storage_key IS NOT NULL
               ORDER BY id""",
            chat_id,
        )
    return [str(row["preview_storage_key"]) for row in rows]


async def delete_telegram_assets_for_chat(pool: asyncpg.Pool, chat_id: int) -> int:
    """Delete indexed Telegram metadata, embeddings, previews metadata and review sessions for one chat."""
    async with pool.acquire() as connection:
        async with connection.transaction():
            asset_ids = [
                int(row["id"])
                for row in await connection.fetch(
                    """SELECT id FROM visual_assets
                       WHERE source_type='telegram_message' AND chat_id=$1
                       FOR UPDATE""",
                    chat_id,
                )
            ]
            if not asset_ids:
                return 0
            session_ids = [
                row["id"] for row in await connection.fetch(
                    """SELECT id FROM search_evaluation_sessions
                       WHERE candidate_pool_candidate_ids && $1::bigint[]""",
                    asset_ids,
                )
            ]
            if session_ids:
                await connection.execute(
                    "DELETE FROM relevance_feedback WHERE review_session_id=ANY($1::uuid[])",
                    session_ids,
                )
                await connection.execute(
                    "DELETE FROM search_evaluation_sessions WHERE id=ANY($1::uuid[])",
                    session_ids,
                )
            result = await connection.execute(
                """DELETE FROM visual_assets
                   WHERE source_type='telegram_message' AND chat_id=$1""",
                chat_id,
            )
    try:
        return int(result.split()[-1])
    except (ValueError, IndexError):
        return 0


async def delete_reference_asset(pool: asyncpg.Pool, reference_key: str) -> bool:
    """Delete one reference image record, its vectors and its reference feedback."""
    async with pool.acquire() as connection:
        async with connection.transaction():
            exists = await connection.fetchval(
                "SELECT 1 FROM visual_assets WHERE source_type='reference' AND reference_key=$1",
                reference_key,
            )
            if not exists:
                return False
            await connection.execute(
                "DELETE FROM relevance_feedback WHERE reference_key=$1", reference_key
            )
            result = await connection.execute(
                "DELETE FROM visual_assets WHERE source_type='reference' AND reference_key=$1",
                reference_key,
            )
    return result.endswith("1")


async def delete_all_reference_assets(pool: asyncpg.Pool) -> int:
    """Delete references and reference feedback; Telegram candidate rows stay intact."""
    async with pool.acquire() as connection:
        async with connection.transaction():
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
) -> int:
    asset_key = f"ref:{reference_key}"
    async with pool.acquire() as connection:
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
    pool: asyncpg.Pool, asset_id: int, storage_key: str
) -> tuple[bool, str | None]:
    """Atomically replace a Telegram asset preview key and return its previous key."""
    async with pool.acquire() as connection:
        async with connection.transaction():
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
    return True, previous_key


async def get_telegram_asset_preview_key(pool: asyncpg.Pool, asset_id: int) -> str | None:
    async with pool.acquire() as connection:
        return await connection.fetchval(
            """SELECT preview_storage_key FROM visual_assets
               WHERE id=$1 AND source_type='telegram_message'""",
            asset_id,
        )


async def register_processing_host(pool: asyncpg.Pool, token_hash: str, host_label: str) -> None:
    async with pool.acquire() as connection:
        await connection.execute(
            """INSERT INTO processing_host(id,token_hash,host_label,last_seen,updated_at)
               VALUES(1,$1,$2,NOW(),NOW())
               ON CONFLICT(id) DO UPDATE SET token_hash=EXCLUDED.token_hash,
                   host_label=EXCLUDED.host_label,last_seen=NOW(),updated_at=NOW()""",
            token_hash, host_label[:120],
        )


async def verify_processing_host(pool: asyncpg.Pool, token_hash: str) -> bool:
    async with pool.acquire() as connection:
        return bool(await connection.fetchval(
            "SELECT 1 FROM processing_host WHERE id=1 AND token_hash=$1",
            token_hash,
        ))


async def heartbeat_processing_host(
    pool: asyncpg.Pool, active_job_id: UUID | None = None
) -> None:
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.execute(
                "UPDATE processing_host SET last_seen=NOW(),updated_at=NOW() WHERE id=1"
            )
            if active_job_id is not None:
                await connection.execute(
                    """UPDATE search_jobs SET worker_lease_until=NOW()+INTERVAL '60 seconds',
                              updated_at=NOW()
                       WHERE id=$1 AND status='running'""",
                    active_job_id,
                )


async def get_processing_host_status(pool: asyncpg.Pool) -> dict[str, Any]:
    async with pool.acquire() as connection:
        row = await connection.fetchrow(
            """SELECT host_label,last_seen,
                      (last_seen > NOW()-INTERVAL '30 seconds') AS online
               FROM processing_host WHERE id=1"""
        )
    if not row:
        return {"registered": False, "online": False, "host_label": None, "last_seen": None}
    return {
        "registered": True,
        "online": bool(row["online"]),
        "host_label": row["host_label"],
        "last_seen": row["last_seen"].isoformat() if row["last_seen"] else None,
    }


async def claim_next_job(pool: asyncpg.Pool) -> UUID | None:
    async with pool.acquire() as connection:
        async with connection.transaction():
            # Serialize claims for this registered host across multiple browser
            # windows using the same token. One host runs one inference job at a time.
            host = await connection.fetchrow(
                "SELECT id FROM processing_host WHERE id=1 FOR UPDATE"
            )
            if host is None:
                return None
            active_job = await connection.fetchval(
                """SELECT 1 FROM search_jobs
                   WHERE status='running' AND worker_lease_until > NOW()
                   LIMIT 1"""
            )
            if active_job:
                return None
            row = await connection.fetchrow(
                """SELECT id FROM search_jobs
                   WHERE status='queued'
                      OR (status='running' AND
                          (worker_lease_until IS NULL OR worker_lease_until < NOW()))
                   ORDER BY created_at
                   LIMIT 1
                   FOR UPDATE SKIP LOCKED"""
            )
            if row is None:
                return None
            job_id = row["id"]
            await connection.execute(
                """UPDATE search_jobs SET status='running',
                          worker_lease_until=NOW()+INTERVAL '60 seconds',
                          updated_at=NOW()
                   WHERE id=$1""",
                job_id,
            )
            return job_id


async def replace_telegram_dialogs(pool: asyncpg.Pool, items: list[dict[str, Any]]) -> None:
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.execute("DELETE FROM telegram_dialogs")
            if items:
                await connection.executemany(
                    """INSERT INTO telegram_dialogs(chat_id,title,kind,username,entity_class,updated_at)
                       VALUES($1,$2,$3,$4,$5,NOW())
                       ON CONFLICT(chat_id) DO UPDATE SET
                         title=EXCLUDED.title,kind=EXCLUDED.kind,username=EXCLUDED.username,
                         entity_class=EXCLUDED.entity_class,updated_at=NOW()""",
                    [
                        (int(item["id"]), str(item["title"])[:512], item["kind"],
                         item.get("username"), str(item.get("entityClass") or "")[:120])
                        for item in items
                    ],
                )


async def list_telegram_dialogs(pool: asyncpg.Pool) -> list[dict[str, Any]]:
    async with pool.acquire() as connection:
        rows = await connection.fetch(
            """SELECT chat_id AS id,title,kind,username,
                      entity_class AS "entityClass"
               FROM telegram_dialogs ORDER BY title"""
        )
    return [
        {**dict(row), "id": str(row["id"])}
        for row in rows
    ]
