from __future__ import annotations

from typing import Any
from uuid import UUID
import hashlib
import json
import math

from .common import asyncpg, _json_object, _parse_vector, vector_literal
from .storage_cleanup import enqueue_storage_cleanup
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


class ActiveTelegramChatJobError(RuntimeError):
    """Raised when a chat index is still referenced by a queued or active scan job."""


async def delete_telegram_assets_for_chat(
    pool: asyncpg.Pool, chat_id: int
) -> dict[str, int]:
    """Atomically guard active jobs, enqueue previews, and delete one chat index."""
    async with pool.acquire() as connection:
        async with connection.transaction():
            # This is the same transaction-scoped lock acquired by create_job().
            await connection.fetchval(
                """SELECT pg_advisory_xact_lock(
                       hashtextextended('visual-search-chat-index:' || $1::text, 0)
                   )""",
                str(chat_id),
            )
            await connection.fetchval(
                "SELECT pg_advisory_xact_lock(hashtextextended('visual-search-object-storage-lifecycle', 0))"
            )
            active = await connection.fetchval(
                """SELECT EXISTS(
                       SELECT 1 FROM search_jobs
                       WHERE status IN ('queued','running','paused')
                         AND $1=ANY(selected_chat_ids)
                   )""",
                chat_id,
            )
            if active:
                raise ActiveTelegramChatJobError(
                    "A queued, running, or paused scan job still uses this chat."
                )

            asset_rows = await connection.fetch(
                """SELECT id,preview_storage_key FROM visual_assets
                   WHERE source_type='telegram_message' AND chat_id=$1
                   ORDER BY id FOR UPDATE""",
                chat_id,
            )
            if not asset_rows:
                return {"deleted_assets": 0, "queued_previews": 0}

            asset_ids = [int(row["id"]) for row in asset_rows]
            preview_keys = list(dict.fromkeys(
                str(row["preview_storage_key"])
                for row in asset_rows if row["preview_storage_key"]
            ))
            for preview_key in preview_keys:
                await enqueue_storage_cleanup(connection, "telegram_preview", preview_key)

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

            await connection.execute(
                """DELETE FROM visual_assets
                   WHERE source_type='telegram_message' AND chat_id=$1""",
                chat_id,
            )
    return {"deleted_assets": len(asset_ids), "queued_previews": len(preview_keys)}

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
