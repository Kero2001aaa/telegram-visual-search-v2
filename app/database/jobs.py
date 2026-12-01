from __future__ import annotations

from typing import Any
from contextlib import asynccontextmanager
from uuid import UUID
import hashlib
import json
import math

from .common import asyncpg, _json_object, _parse_vector, vector_literal


def _chat_asset_lock_name(chat_id: int) -> str:
    return f"telegram-visual-search:chat-assets:{int(chat_id)}"


async def _lock_chat_asset_scope_in_transaction(connection: Any, chat_ids: list[int]) -> None:
    """Serialize job creation with indexed-asset deletion for every selected chat."""
    for chat_id in sorted({int(value) for value in chat_ids}):
        await connection.fetchval(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            _chat_asset_lock_name(chat_id),
        )


@asynccontextmanager
async def chat_asset_scope_lock(pool: asyncpg.Pool, chat_id: int):
    """Hold the same chat-scope lock while checking jobs and deleting indexed assets."""
    lock_name = _chat_asset_lock_name(chat_id)
    async with pool.acquire() as connection:
        await connection.fetchval(
            "SELECT pg_advisory_lock(hashtextextended($1, 0))",
            lock_name,
        )
        try:
            yield connection
        finally:
            released = await connection.fetchval(
                "SELECT pg_advisory_unlock(hashtextextended($1, 0))",
                lock_name,
            )
            if released is False:
                raise RuntimeError("Chat asset scope advisory lock was not held during release")


async def create_job(pool: asyncpg.Pool, *, job_id: UUID, title: str, search_mode: str,
                     selected_chat_ids: list[int], requested_since: Any, top_k: int,
                     max_messages: int = 2000, analysis_depth: str = "deep") -> None:
    async with pool.acquire() as connection:
        async with connection.transaction():
            await _lock_chat_asset_scope_in_transaction(connection, selected_chat_ids)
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
