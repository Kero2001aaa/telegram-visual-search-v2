from __future__ import annotations

from typing import Any

from .common import asyncpg

OBJECT_STORAGE_KINDS = frozenset({"reference", "telegram_preview"})


def _validate_object(object_kind: str, object_key: str) -> tuple[str, str]:
    kind = str(object_kind).strip()
    key = str(object_key).strip()
    if kind not in OBJECT_STORAGE_KINDS:
        raise ValueError("Unsupported object storage cleanup kind")
    if not key or len(key) > 1024:
        raise ValueError("Invalid object storage key")
    return kind, key


async def reserve_storage_cleanup(
    pool: asyncpg.Pool,
    object_kind: str,
    object_key: str,
    *,
    delay_seconds: int = 900,
) -> None:
    """Persist a delayed cleanup intent before uploading a new object.

    If the request dies after upload but before its metadata transaction commits,
    the staged row becomes eligible and eventually removes the orphan.
    """
    kind, key = _validate_object(object_kind, object_key)
    if type(delay_seconds) is not int or not 1 <= delay_seconds <= 3600:
        raise ValueError("Cleanup staging delay must be between 1 and 3600 seconds")
    async with pool.acquire() as connection:
        await connection.execute(
            """INSERT INTO object_storage_cleanup_outbox(
                   object_kind, object_key, status, available_at
               ) VALUES($1,$2,'staged',NOW()+($3 * INTERVAL '1 second'))
               ON CONFLICT(object_kind,object_key) DO UPDATE SET
                   status='staged', attempts=0,
                   available_at=EXCLUDED.available_at,
                   lease_until=NULL, last_error=NULL,
                   completed_at=NULL, updated_at=NOW()""",
            kind, key, delay_seconds,
        )


async def enqueue_storage_cleanup(
    connection: Any, object_kind: str, object_key: str
) -> None:
    """Enqueue an already-unreferenced object in the caller's DB transaction."""
    kind, key = _validate_object(object_kind, object_key)
    await connection.execute(
        """INSERT INTO object_storage_cleanup_outbox(
               object_kind, object_key, status, available_at
           ) VALUES($1,$2,'pending',NOW())
           ON CONFLICT(object_kind,object_key) DO UPDATE SET
               status='pending', available_at=NOW(),
               lease_until=NULL, last_error=NULL,
               completed_at=NULL, updated_at=NOW()""",
        kind, key,
    )


async def cancel_staged_storage_cleanup(
    connection: Any, object_kind: str, object_key: str
) -> bool:
    kind, key = _validate_object(object_kind, object_key)
    result = await connection.execute(
        """UPDATE object_storage_cleanup_outbox
           SET status='completed', completed_at=NOW(), lease_until=NULL,
               last_error=NULL, updated_at=NOW()
           WHERE object_kind=$1 AND object_key=$2 AND status='staged'""",
        kind, key,
    )
    return result.endswith("1")


async def make_storage_cleanup_due(
    pool: asyncpg.Pool, object_kind: str, object_key: str
) -> bool:
    kind, key = _validate_object(object_kind, object_key)
    async with pool.acquire() as connection:
        result = await connection.execute(
            """UPDATE object_storage_cleanup_outbox
               SET status='pending', attempts=0, available_at=NOW(),
                   lease_until=NULL, last_error=NULL, completed_at=NULL,
                   updated_at=NOW()
               WHERE object_kind=$1 AND object_key=$2
                 AND status IN ('staged','completed')""",
            kind, key,
        )
    return result.endswith("1")


async def claim_storage_cleanup_items(
    pool: asyncpg.Pool, *, limit: int = 10, lease_seconds: int = 120
) -> list[dict[str, Any]]:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Cleanup batch size must be between 1 and 100")
    if type(lease_seconds) is not int or not 10 <= lease_seconds <= 3600:
        raise ValueError("Cleanup lease must be between 10 and 3600 seconds")
    async with pool.acquire() as connection:
        async with connection.transaction():
            rows = await connection.fetch(
                """WITH due AS (
                       SELECT id
                       FROM object_storage_cleanup_outbox
                       WHERE status IN ('staged','pending')
                         AND available_at <= NOW()
                         AND (lease_until IS NULL OR lease_until < NOW())
                       ORDER BY available_at, id
                       FOR UPDATE SKIP LOCKED
                       LIMIT $1
                   )
                   UPDATE object_storage_cleanup_outbox AS item
                   SET status='pending',
                       attempts=item.attempts+1,
                       lease_until=NOW()+($2 * INTERVAL '1 second'),
                       updated_at=NOW()
                   FROM due
                   WHERE item.id=due.id
                   RETURNING item.id, item.object_kind, item.object_key,
                             item.attempts, item.lease_until""",
                limit, lease_seconds,
            )
    return [dict(row) for row in rows]


async def process_storage_cleanup_item(
    pool: asyncpg.Pool,
    cleanup_id: int,
    delete_object_async,
) -> bool:
    """Delete one claimed object while serializing against metadata changes.

    The shared transaction-scoped advisory lock is also acquired by reference
    uploads/deletes, preview replacement, and chat-index deletion. This closes
    the race where an upload commits metadata while a cleanup is deleting its
    newly uploaded object.
    """
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.fetchval(
                "SELECT pg_advisory_xact_lock(hashtextextended('visual-search-object-storage-lifecycle', 0))"
            )
            row = await connection.fetchrow(
                """SELECT object_kind, object_key
                   FROM object_storage_cleanup_outbox
                   WHERE id=$1 AND status='pending'
                     AND lease_until IS NOT NULL AND lease_until >= NOW()
                   FOR UPDATE""",
                cleanup_id,
            )
            if row is None:
                return False

            object_kind = str(row["object_kind"])
            object_key = str(row["object_key"])
            referenced = await connection.fetchval(
                """SELECT EXISTS(
                       SELECT 1 FROM visual_assets
                       WHERE ($1='reference' AND source_type='reference' AND storage_key=$2)
                          OR ($1='telegram_preview' AND source_type='telegram_message'
                              AND preview_storage_key=$2)
                   )""",
                object_kind, object_key,
            )
            if not referenced:
                await delete_object_async(object_kind, object_key)

            await connection.execute(
                """UPDATE object_storage_cleanup_outbox
                   SET status='completed', completed_at=NOW(), lease_until=NULL,
                       last_error=NULL, updated_at=NOW()
                   WHERE id=$1""",
                cleanup_id,
            )
            return True


async def storage_object_is_referenced(
    pool: asyncpg.Pool, object_kind: str, object_key: str
) -> bool:
    kind, key = _validate_object(object_kind, object_key)
    async with pool.acquire() as connection:
        return bool(await connection.fetchval(
            """SELECT EXISTS(
                   SELECT 1 FROM visual_assets
                   WHERE ($1='reference' AND source_type='reference' AND storage_key=$2)
                      OR ($1='telegram_preview' AND source_type='telegram_message'
                          AND preview_storage_key=$2)
               )""",
            kind, key,
        ))


async def complete_storage_cleanup(pool: asyncpg.Pool, cleanup_id: int) -> bool:
    async with pool.acquire() as connection:
        result = await connection.execute(
            """UPDATE object_storage_cleanup_outbox
               SET status='completed', completed_at=NOW(), lease_until=NULL,
                   last_error=NULL, updated_at=NOW()
               WHERE id=$1 AND status='pending' AND completed_at IS NULL""",
            cleanup_id,
        )
    return result.endswith("1")


async def retry_storage_cleanup(
    pool: asyncpg.Pool, cleanup_id: int, error_kind: str
) -> bool:
    # Persist only the exception class, never an error string that might contain
    # endpoint details or credential-bearing URLs.
    safe_error = str(error_kind).strip()[:120] or "StorageCleanupError"
    async with pool.acquire() as connection:
        result = await connection.execute(
            """UPDATE object_storage_cleanup_outbox
               SET status='pending',
                   available_at=NOW() + (
                       LEAST(3600, (5 * power(2, LEAST(attempts, 10)))::int)
                       * INTERVAL '1 second'
                   ),
                   lease_until=NULL, last_error=$2, updated_at=NOW()
               WHERE id=$1 AND status='pending' AND completed_at IS NULL""",
            cleanup_id, safe_error,
        )
    return result.endswith("1")
