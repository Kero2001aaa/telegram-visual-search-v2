"""Database pool creation and checksum-verified schema initialization."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .common import asyncpg

BASE_DIR = Path(__file__).resolve().parents[2]
SCHEMA_FILE = BASE_DIR / "sql" / "001_initial.sql"
FEEDBACK_MODE_MIGRATION_FILE = BASE_DIR / "sql" / "002_feedback_per_mode.sql"
BLIND_REVIEW_MIGRATION_FILE = BASE_DIR / "sql" / "003_blind_review_sessions.sql"
OBJECT_STORAGE_CLEANUP_MIGRATION_FILE = BASE_DIR / "sql" / "004_object_storage_cleanup.sql"
RANKING_EVIDENCE_MIGRATION_FILE = BASE_DIR / "sql" / "005_ranking_evidence.sql"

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
        (4, OBJECT_STORAGE_CLEANUP_MIGRATION_FILE),
        (5, RANKING_EVIDENCE_MIGRATION_FILE),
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
