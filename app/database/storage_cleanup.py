"""Database repository for durable external object cleanup intents."""
from __future__ import annotations

from typing import Any

from .common import asyncpg

_ALLOWED_PREFIXES = {
    "reference": "references/",
    "preview": "telegram-previews/",
}


def _validate_object_key(object_kind: str, object_key: str) -> None:
    prefix = _ALLOWED_PREFIXES.get(object_kind)
    if prefix is None:
        raise ValueError("Unsupported object storage cleanup kind")
    if not isinstance(object_key, str) or not object_key.startswith(prefix):
        raise ValueError("Object key does not match its cleanup kind")
    if len(object_key) > 1024:
        raise ValueError("Object storage key is too long")


async def enqueue_object_cleanup_on_connection(
    connection: Any, object_kind: str, object_key: str
) -> None:
    _validate_object_key(object_kind, object_key)
    await connection.execute(
        """INSERT INTO pending_object_storage_cleanup(object_kind,object_key)
           VALUES($1,$2)
           ON CONFLICT(object_kind,object_key) DO NOTHING""",
        object_kind, object_key,
    )


async def enqueue_object_cleanup(
    pool: asyncpg.Pool, object_kind: str, object_key: str
) -> None:
    async with pool.acquire() as connection:
        async with connection.transaction():
            await enqueue_object_cleanup_on_connection(connection, object_kind, object_key)


async def claim_due_object_cleanups(
    pool: asyncpg.Pool, limit: int = 25
) -> list[dict[str, Any]]:
    if not 1 <= limit <= 100:
        raise ValueError("Cleanup batch limit must be between 1 and 100")
    async with pool.acquire() as connection:
        async with connection.transaction():
            rows = await connection.fetch(
                """WITH due AS (
                       SELECT id
                       FROM pending_object_storage_cleanup
                       WHERE next_attempt_at <= NOW()
                         AND (lease_until IS NULL OR lease_until < NOW())
                       ORDER BY next_attempt_at, id
                       FOR UPDATE SKIP LOCKED
                       LIMIT $1
                   )
                   UPDATE pending_object_storage_cleanup AS pending
                   SET lease_until=NOW()+INTERVAL '5 minutes',
                       attempt_count=pending.attempt_count+1,
                       updated_at=NOW()
                   FROM due
                   WHERE pending.id=due.id
                   RETURNING pending.id,pending.object_kind,pending.object_key,
                             pending.attempt_count""",
                limit,
            )
    return [dict(row) for row in rows]


async def object_key_is_referenced(
    pool: asyncpg.Pool, object_kind: str, object_key: str
) -> bool:
    _validate_object_key(object_kind, object_key)
    async with pool.acquire() as connection:
        return bool(await connection.fetchval(
            """SELECT EXISTS(
                   SELECT 1 FROM visual_assets
                   WHERE ($1='reference' AND storage_key=$2)
                      OR ($1='preview' AND preview_storage_key=$2)
               )""",
            object_kind, object_key,
        ))


async def complete_object_cleanup(pool: asyncpg.Pool, cleanup_id: int) -> None:
    async with pool.acquire() as connection:
        await connection.execute(
            "DELETE FROM pending_object_storage_cleanup WHERE id=$1",
            cleanup_id,
        )


async def retry_object_cleanup(
    pool: asyncpg.Pool, cleanup_id: int, attempt_count: int, error_type: str
) -> None:
    delay_seconds = min(3600, 5 * (2 ** min(max(attempt_count - 1, 0), 10)))
    async with pool.acquire() as connection:
        await connection.execute(
            """UPDATE pending_object_storage_cleanup
               SET lease_until=NULL,
                   next_attempt_at=NOW()+($2::double precision * INTERVAL '1 second'),
                   last_error=$3,
                   updated_at=NOW()
               WHERE id=$1""",
            cleanup_id, delay_seconds, str(error_type)[:120],
        )
