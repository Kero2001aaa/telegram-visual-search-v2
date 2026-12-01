from __future__ import annotations

from typing import Any
from uuid import UUID
import hashlib
import json
import math

from .common import asyncpg, _json_object, _parse_vector, vector_literal
async def list_telegram_preview_keys_for_chat_on_connection(
    connection: Any, chat_id: int
) -> list[str]:
    rows = await connection.fetch(
        """SELECT preview_storage_key FROM visual_assets
           WHERE source_type='telegram_message' AND chat_id=$1
             AND preview_storage_key IS NOT NULL
           ORDER BY id""",
        chat_id,
    )
    return [str(row["preview_storage_key"]) for row in rows]


async def list_telegram_preview_keys_for_chat(pool: asyncpg.Pool, chat_id: int) -> list[str]:
    async with pool.acquire() as connection:
        return await list_telegram_preview_keys_for_chat_on_connection(connection, chat_id)


async def delete_telegram_assets_for_chat_on_connection(
    connection: Any, chat_id: int
) -> int:
    """Delete indexed Telegram metadata, embeddings, previews metadata and review sessions for one chat."""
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


async def delete_telegram_assets_for_chat(pool: asyncpg.Pool, chat_id: int) -> int:
    async with pool.acquire() as connection:
        return await delete_telegram_assets_for_chat_on_connection(connection, chat_id)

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
