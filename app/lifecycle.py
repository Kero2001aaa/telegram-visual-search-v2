"""Application startup and shutdown lifecycle."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from . import object_storage
from .object_storage_cleanup import run_object_storage_cleanup_loop


def create_lifespan(settings, db, asyncpg, logger):
    @asynccontextmanager
    async def lifespan(application):
        application.state.db_pool = None
        cleanup_task = None
        if settings.database_url:
            try:
                if asyncpg is None:
                    raise RuntimeError("asyncpg package is missing; install requirements.txt")
                pool = await db.open_pool(settings.database_url)
                await db.initialize(pool)
                application.state.db_pool = pool
                logger.info("Database pool ready; schema checked")
                if object_storage.is_configured():
                    cleanup_task = asyncio.create_task(
                        run_object_storage_cleanup_loop(pool, logger),
                        name="object-storage-cleanup",
                    )
                    logger.info("Object Storage cleanup retry loop started")
            except Exception:
                logger.exception("Database initialization failed")
                raise
        try:
            yield
        finally:
            if cleanup_task is not None:
                cleanup_task.cancel()
                try:
                    await cleanup_task
                except asyncio.CancelledError:
                    pass
            pool = getattr(application.state, "db_pool", None)
            if pool is not None:
                await pool.close()
    return lifespan
