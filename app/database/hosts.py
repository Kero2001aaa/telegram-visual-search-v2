from __future__ import annotations

from typing import Any
from uuid import UUID
import hashlib
import json
import math

from .common import asyncpg, _json_object, _parse_vector, vector_literal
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
