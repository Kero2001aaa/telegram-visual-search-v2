"""Application startup and shutdown lifecycle."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any


async def process_storage_cleanup_batch(
    pool: Any,
    db: Any,
    object_storage: Any,
    logger: Any,
    *,
    batch_size: int = 10,
) -> int:
    """Process one bounded batch of durable object-cleanup intents."""
    items = await db.claim_storage_cleanup_items(pool, limit=batch_size, lease_seconds=120)
    processed = 0
    for item in items:
        cleanup_id = int(item["id"])
        object_kind = str(item["object_kind"])
        object_key = str(item["object_key"])
        try:
            if await db.storage_object_is_referenced(pool, object_kind, object_key):
                await db.complete_storage_cleanup(pool, cleanup_id)
                processed += 1
                continue

            if object_kind == "reference":
                delete_object = object_storage.delete_reference_object
            elif object_kind == "telegram_preview":
                delete_object = object_storage.delete_preview_object
            else:
                raise ValueError("Unsupported object storage cleanup kind")

            await asyncio.to_thread(delete_object, object_key)
            await db.complete_storage_cleanup(pool, cleanup_id)
            processed += 1
        except asyncio.CancelledError:
            # Leave the lease to expire; another process may safely reclaim it.
            raise
        except Exception as error:
            logger.warning(
                "Object cleanup failed (kind=%s, id=%s, error=%s)",
                object_kind, cleanup_id, type(error).__name__,
            )
            try:
                await db.retry_storage_cleanup(pool, cleanup_id, type(error).__name__)
            except Exception:
                logger.exception("Could not schedule object cleanup retry (id=%s)", cleanup_id)
    return processed


async def _storage_cleanup_loop(pool: Any, db: Any, object_storage: Any, logger: Any) -> None:
    while True:
        try:
            processed = await process_storage_cleanup_batch(
                pool, db, object_storage, logger, batch_size=10
            )
            await asyncio.sleep(1 if processed else 30)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Object cleanup worker iteration failed")
            await asyncio.sleep(30)


def create_lifespan(settings, db, asyncpg, logger, object_storage=None):
    @asynccontextmanager
    async def lifespan(application):
        application.state.db_pool = None
        cleanup_task = None
        pool = None
        try:
            if settings.database_url:
                try:
                    if asyncpg is None:
                        raise RuntimeError("asyncpg is required when DATABASE_URL is configured")
                    pool = await db.open_pool(settings.database_url)
                    await db.initialize(pool)
                    application.state.db_pool = pool
                    logger.info("Database pool ready; schema checked")
                    if object_storage is not None:
                        cleanup_task = asyncio.create_task(
                            _storage_cleanup_loop(pool, db, object_storage, logger),
                            name="visual-search-object-storage-cleanup",
                        )
                        application.state.storage_cleanup_task = cleanup_task
                except Exception:
                    logger.exception("Database initialization failed")
                    raise
            yield
        finally:
            if cleanup_task is not None:
                cleanup_task.cancel()
                try:
                    await cleanup_task
                except asyncio.CancelledError:
                    pass
            if pool is not None:
                await pool.close()
            application.state.db_pool = None
    return lifespan
