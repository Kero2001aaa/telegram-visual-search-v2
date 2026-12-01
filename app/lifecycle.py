"""Application startup and shutdown lifecycle."""
from __future__ import annotations
from contextlib import asynccontextmanager

def create_lifespan(settings, db, asyncpg, logger):
    @asynccontextmanager
    async def lifespan(application):
        application.state.db_pool = None
        if settings.database_url:
            try:
                if asyncpg is None:
                    raise RuntimeError("asyncpg package is missing; install requirements.txt")
                pool = await db.open_pool(settings.database_url)
                await db.initialize(pool)
                application.state.db_pool = pool
                logger.info("Database pool ready; schema checked")
            except Exception:
                logger.exception("Database initialization failed")
                raise
        yield
        pool = getattr(application.state, "db_pool", None)
        if pool is not None:
            await pool.close()
    return lifespan
